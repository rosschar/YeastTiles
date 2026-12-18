"""Background workers for the field-flattening diagnostic tab.

`PipelineController` owns a long-lived `QThread` running `FocusPipelineWorker`
and debounces rapid parameter edits (a dragged spinbox shouldn't trigger a
recompute per tick). `FocusPipelineWorker` caches the expensive Stage A
(`compute_tile_variance_stack`, touches every pixel) separately from the
cheap Stages B-D (peak-finding, poly fit, resample), keyed on whichever
inputs actually changed.

`BatchWorker` and its per-stage subclasses are unrelated and simpler: no
caching needed, just iterate files and call that stage's `*_and_save`.

Structural reference (not API-identical, since pyvistra's ZProjectionWorker
is coupled to its own buffer/viewer types): pyvistra/widgets/z_projection_dialog.py's
QObject-worker-on-QThread + progress/finished/error/cancelled signal pattern.
"""

from dataclasses import dataclass, replace
from pathlib import Path

from qtpy.QtCore import QObject, QThread, QTimer, Signal
from tileclass.training.supervised import TrainingCancelled, TrainingParams, train_classifier
from tileclass.training.vicreg import VICRegParams, pretrain_vicreg

from yeastprep.core.channels import ChannelSelection
from yeastprep.core.classify import classify_pool
from yeastprep.core.combined_tiff import read_direct_input
from yeastprep.core.deconvolve import (
    DeconvolveParams,
    DeconvolveProcessResult,
    deconvolve_and_save,
    run_deconvolve,
)
from yeastprep.core.denoise import (
    DenoiseParams,
    DenoiseProcessResult,
    denoise_and_save,
    run_denoise,
)
from yeastprep.core.direct_input import DirectInputParams, prepare_direct_input
from tileclass.tiff_source import VOLUME_FOLDER
from yeastprep.core.volume_processing import VolumeParams, prepare_volume
from yeastprep.core.focus import (
    compute_tile_variance_stack,
    fit_focal_indices_to_poly2d,
    peaks_from_variance_stack,
)
from yeastprep.core.pipeline import (
    FlattenFieldParams,
    FocusDiagnostics,
    LoadedVolume,
    ProcessResult,
    compute_focal_slice,
    load_volume,
    process_and_save,
)
from yeastprep.core.project_scan import ProjectScanSnapshot, scan_project
from yeastprep.core.segmentation import (
    SegmentationParams,
    SegmentationResult,
    SegmentProcessResult,
    get_model,
    run_segmentation,
    segment_and_save,
)
from yeastprep.core.tiles import TileExportResult, TileParams, append_tile_index, export_tiles


class DebouncedController(QObject):
    """Shared main-thread-side manager for a `(payload, source_id, params,
    request_id)`-shaped pipeline worker: owns the worker's QThread,
    debounces rapid parameter changes, and tags each request with a
    monotonic id so the GUI can tell which params a given result
    corresponds to.

    `dedupe_key_fn(payload, source_id, params)`, if given, makes `schedule`
    a no-op when neither the upstream source nor the params changed since
    the last submit -- e.g. the user editing an unrelated param while on a
    different tab. `PipelineController` (the flatten-diagnostics
    controller) passes `dedupe_key_fn=None` to keep its original
    always-debounce behavior; the other three controllers pass
    `lambda payload, source_id, params: (source_id, params)`."""

    result_ready = Signal(object)
    error = Signal(str)
    _request_signal = Signal(object, object, object, int)

    def __init__(self, worker: QObject, debounce_ms: int = 300, dedupe_key_fn=None, parent=None):
        super().__init__(parent)
        self._dedupe_key_fn = dedupe_key_fn
        self._request_id = 0
        self._pending = None  # (payload, source_id, params) awaiting debounce flush
        self._last_submitted_key = None

        self._thread = QThread()
        self._worker = worker
        self._worker.moveToThread(self._thread)
        self._worker.result_ready.connect(self.result_ready)
        self._worker.error.connect(self._on_worker_error)
        self._request_signal.connect(self._worker.request)
        self._thread.start()

        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(debounce_ms)
        self._debounce_timer.timeout.connect(self._flush)

    def schedule(self, payload, source_id, params):
        """Debounced request -- coalesces rapid edits into one recompute
        after the user pauses; a no-op if `dedupe_key_fn` says nothing
        actually changed since the last submit."""
        if self._dedupe_key_fn is not None:
            cache_key = self._dedupe_key_fn(payload, source_id, params)
            if cache_key == self._last_submitted_key:
                return
        self._pending = (payload, source_id, params)
        self._debounce_timer.start()

    def recompute_now(self, payload, source_id, params):
        """Immediate request, bypassing both the debounce timer and the
        unchanged-input check."""
        self._debounce_timer.stop()
        self._pending = None
        self._submit(payload, source_id, params)

    def _flush(self):
        if self._pending is not None:
            payload, source_id, params = self._pending
            self._pending = None
            self._submit(payload, source_id, params)

    def _submit(self, payload, source_id, params):
        if self._dedupe_key_fn is not None:
            self._last_submitted_key = self._dedupe_key_fn(payload, source_id, params)
        self._request_id += 1
        self._request_signal.emit(payload, source_id, params, self._request_id)

    def _on_worker_error(self, message: str, request_id: int):
        # Same rule pages apply to results: a request that's since been
        # superseded (or invalidated) mustn't report over the current one.
        if request_id == self._request_id:
            self.error.emit(message)

    def latest_request_id(self) -> int:
        return self._request_id

    def invalidate(self):
        """Drop any pending (debounced) request and mark every in-flight
        one stale, so its result fails the page's `latest_request_id()`
        check -- for when the page switches to showing something this
        controller didn't produce (a different file, or a saved output).
        Also forgets the dedupe key, so re-requesting the same input
        afterwards isn't skipped as unchanged."""
        self._debounce_timer.stop()
        self._pending = None
        self._last_submitted_key = None
        self._request_id += 1

    def shutdown(self):
        self._thread.quit()
        self._thread.wait()


class SimplePipelineWorker(QObject):
    """Shared worker for the three stage previews whose `request()` is
    just `result_cls(request_id, source_id, payload, compute_fn(payload,
    params))` wrapped in a try/except -- `SegmentationPipelineWorker`,
    `DenoisePipelineWorker`, and `DeconvolvePipelineWorker`'s bodies before
    this consolidation. `compute_fn(payload, params)` is one of
    `run_denoise`/`run_deconvolve`/a small segmentation adapter (see
    below); `result_cls` is that stage's existing 4-field result
    dataclass, unchanged."""

    result_ready = Signal(object)
    error = Signal(str, int)  # message, request_id

    def __init__(self, compute_fn, result_cls):
        super().__init__()
        self._compute_fn = compute_fn
        self._result_cls = result_cls

    def request(self, payload, source_id, params, request_id: int):
        try:
            computed = self._compute_fn(payload, params)
            self.result_ready.emit(self._result_cls(request_id, source_id, payload, computed))
        except Exception as exc:
            self.error.emit(str(exc), request_id)


@dataclass
class ProjectScanResult:
    request_id: int
    source_id: str
    payload: str  # project root
    scan: ProjectScanSnapshot


def _run_project_scan(root: str, params) -> ProjectScanSnapshot:
    raw_pattern, segmentation_override, stage_keys = params
    return scan_project(root, raw_pattern, segmentation_override, stage_keys)


class ProjectScanController(DebouncedController):
    """Debounced controller for `ProjectTreePanel`'s background project
    scan (`core.project_scan.scan_project`) -- keeps the glob+stat walk of
    every stage folder off the GUI thread, since on a slow external/network
    drive with hundreds of raw files that walk alone can take long enough
    to make the app look hung (and get force-killed as "not responding").
    `dedupe_key_fn` collapses back-to-back triggers for the same project
    with unchanged params (e.g. `set_project_root` immediately writing a
    default raw pattern) into a single scan."""

    def __init__(self):
        super().__init__(
            SimplePipelineWorker(_run_project_scan, ProjectScanResult),
            debounce_ms=150,
            dedupe_key_fn=lambda payload, source_id, params: (payload, params),
        )


@dataclass
class PipelineResult:
    request_id: int
    volume: LoadedVolume
    diagnostics: FocusDiagnostics
    focal_slice: object


class FocusPipelineWorker(QObject):
    """Lives on its own QThread. `request()` is invoked via a queued
    connection from `PipelineController`, so calls execute one at a time,
    in submission order, on the worker thread."""

    stage_a_done = Signal(object)  # LoadedVolume
    result_ready = Signal(object)  # PipelineResult
    error = Signal(str, int)  # message, request_id

    def __init__(self):
        super().__init__()
        self._cache_key = None
        self._cached_volume = None
        self._cached_variance_stack = None

    def request(self, path, channels: ChannelSelection, params: FlattenFieldParams, request_id: int):
        try:
            cache_key = (
                str(path),
                channels.brightfield,
                channels.projection,
                params.num_tiles_y,
                params.num_tiles_x,
            )
            if cache_key != self._cache_key:
                volume = load_volume(path, channels)
                variance_stack = compute_tile_variance_stack(
                    volume.img3d, params.num_tiles_y, params.num_tiles_x
                )
                self._cached_volume = volume
                self._cached_variance_stack = variance_stack
                self._cache_key = cache_key
                self.stage_a_done.emit(volume)
            else:
                volume = self._cached_volume
                variance_stack = self._cached_variance_stack

            coarse = peaks_from_variance_stack(
                variance_stack, params.inverted_variance_prominence
            )
            _Nz, Ny, Nx = volume.img3d.shape
            fine = fit_focal_indices_to_poly2d(
                coarse, Nx, Ny, variance_stack.tile_info, poly_degree=params.poly_degree
            )
            diagnostics = FocusDiagnostics(
                variance_stack=variance_stack,
                coarse_focal_indices=coarse,
                fine_focus_indices=fine,
            )
            focal_slice = compute_focal_slice(volume, diagnostics, params)

            self.result_ready.emit(
                PipelineResult(
                    request_id=request_id,
                    volume=volume,
                    diagnostics=diagnostics,
                    focal_slice=focal_slice,
                )
            )
        except Exception as exc:
            self.error.emit(str(exc), request_id)


class PipelineController(DebouncedController):
    """Debounced controller for the flatten-diagnostics pipeline. Sits on
    top of `FocusPipelineWorker`'s own Stage-A/B-D caching, so it always
    debounces rather than deduping on an unchanged-input check (no
    `dedupe_key_fn`) -- identical to its pre-consolidation behavior. Adds
    `stage_a_done`, the one signal `FocusPipelineWorker` has that the
    other three stage workers don't."""

    stage_a_done = Signal(object)

    def __init__(self, debounce_ms: int = 300, parent=None):
        worker = FocusPipelineWorker()
        super().__init__(worker, debounce_ms=debounce_ms, dedupe_key_fn=None, parent=parent)
        worker.stage_a_done.connect(self.stage_a_done)

    def schedule(self, path, channels: ChannelSelection, params: FlattenFieldParams):
        super().schedule(path, channels, params)

    def recompute_now(self, path, channels: ChannelSelection, params: FlattenFieldParams):
        super().recompute_now(path, channels, params)


class BatchWorker(QObject):
    """Shared shape of every stage's batch run: iterate `paths`, call
    `_process(path)` (one stage's `*_and_save`, which already catches its
    own per-file errors), and report each result. Lives on a QThread the
    page owns, started via `thread.started -> run`.

    `finished` always fires, even when the run dies on something no
    per-file catch covers (a model that won't load, an index that can't be
    written) -- the page's cleanup (re-enabling the button, stopping the
    thread) hangs off it, so a run that skipped it would leave the page
    stuck "running". Such failures are reported via `error` first."""

    progress = Signal(int, int, str)  # done, total, current_name
    file_result = Signal(object)  # the stage's per-file result dataclass
    error = Signal(str)  # a failure that stopped the whole run
    finished = Signal()
    cancelled = Signal()

    def __init__(self, paths: list[Path]):
        super().__init__()
        self._paths = list(paths)
        self._cancel_requested = False

    @property
    def total(self) -> int:
        return len(self._paths)

    def cancel(self):
        self._cancel_requested = True

    def _setup(self):
        """Once-per-run preparation (e.g. loading a model), before any file."""

    def _process(self, path: Path):
        raise NotImplementedError

    def run(self):
        try:
            self._setup()
            total = len(self._paths)
            for done, path in enumerate(self._paths, start=1):
                if self._cancel_requested:
                    self.cancelled.emit()
                    return
                self.progress.emit(done - 1, total, Path(path).name)
                self.file_result.emit(self._process(path))
                self.progress.emit(done, total, Path(path).name)
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished.emit()


class BatchProcessWorker(BatchWorker):
    def __init__(
        self,
        paths: list[Path],
        outdir: Path,
        params: FlattenFieldParams,
        channels: ChannelSelection,
    ):
        super().__init__(paths)
        self._outdir = outdir
        self._params = params
        self._channels = channels

    def _process(self, path) -> ProcessResult:
        return process_and_save(path, self._outdir, self._params, self._channels)


@dataclass
class SegmentationPipelineResult:
    request_id: int
    source_id: int
    focal_slice: object
    result: SegmentationResult


def _run_segmentation_for_pipeline(focal_slice, params: SegmentationParams) -> SegmentationResult:
    """`SimplePipelineWorker`-shaped adapter over `run_segmentation`: unlike
    denoise/deconvolve, segmentation needs a model looked up from
    `params.model_path` before the forward pass."""
    model = get_model(params.model_path)
    return run_segmentation(model, focal_slice, params)


def _new_segmentation_worker() -> SimplePipelineWorker:
    return SimplePipelineWorker(_run_segmentation_for_pipeline, SegmentationPipelineResult)


class SegmentationController(DebouncedController):
    """Debounced controller for live segmentation preview. The cache key is
    (source_id, params) rather than a hash of the focal-slice array itself:
    main_window bumps a single monotonic counter every time the "current"
    focal slice changes for *any* reason -- a new flatten-pipeline result,
    or the user picking an already-processed tiff straight off disk -- so
    that counter is a free, exact stand-in for "did the upstream image
    actually change," regardless of which source it came from."""

    def __init__(self, debounce_ms: int = 300, parent=None):
        super().__init__(
            _new_segmentation_worker(),
            debounce_ms=debounce_ms,
            dedupe_key_fn=lambda payload, source_id, params: (source_id, params),
            parent=parent,
        )

    def schedule(self, focal_slice, source_id: int, params: SegmentationParams):
        """Debounced request -- a no-op if neither the upstream focal
        slice nor the segmentation params changed since the last submit
        (e.g. the user is editing a flatten-only param while on the
        Segmentation tab)."""
        super().schedule(focal_slice, source_id, params)

    def recompute_now(self, focal_slice, source_id: int, params: SegmentationParams):
        super().recompute_now(focal_slice, source_id, params)


class SegmentationBatchWorker(BatchWorker):
    """Segment prepared stage images or create a direct view from each source."""

    def __init__(
        self, paths: list[Path], params: SegmentationParams, *,
        direct_folder: Path | None = None, direct_params: DirectInputParams = DirectInputParams(),
        volume_params: VolumeParams | None = None,
    ):
        super().__init__(paths)
        self._params = params
        self._model = None
        self._direct_folder = direct_folder
        self._direct_params = direct_params
        self._volume_params = volume_params

    def _setup(self):
        self._model = get_model(self._params.model_path)

    def _process(self, path) -> SegmentProcessResult:
        if self._direct_folder is None:
            return segment_and_save(path, self._model, self._params)
        try:
            volume = None
            if self._volume_params is not None:
                view_path = self._direct_folder / f"{path.stem}.tiff"
                if view_path.exists():
                    saved = read_direct_input(view_path) or {}
                    wants_volume = bool(self._volume_params.denoise_channels or self._volume_params.psf_paths)
                    if bool(saved.get("volume")) != wants_volume:
                        raise ValueError(
                            "This field already has a segmentation view with a different volume input. "
                            "Use a separate project copy to preserve the existing masks and tiles."
                        )
                volume = prepare_volume(
                    path, self._direct_folder.parent / VOLUME_FOLDER, self._volume_params,
                    cancelled=lambda: self._cancel_requested,
                )
            view = prepare_direct_input(
                path, self._direct_folder, self._direct_params,
                volume_requested=self._volume_params is not None, volume_path=volume,
            )
        except Exception as exc:
            return SegmentProcessResult(path=path, success=False, error=str(exc))
        return replace(segment_and_save(view, self._model, self._params), path=path)


@dataclass
class DenoisePipelineResult:
    request_id: int
    source_id: int
    before: object
    after: object


def _new_denoise_worker() -> SimplePipelineWorker:
    return SimplePipelineWorker(run_denoise, DenoisePipelineResult)


class DenoiseController(DebouncedController):
    """Runs the Denoise page's preview fit off the GUI thread."""

    def __init__(self, debounce_ms: int = 300, parent=None):
        super().__init__(
            _new_denoise_worker(),
            debounce_ms=debounce_ms,
            dedupe_key_fn=lambda payload, source_id, params: (source_id, params),
            parent=parent,
        )

    def schedule(self, image, source_id: int, params: DenoiseParams):
        super().schedule(image, source_id, params)

    def recompute_now(self, image, source_id: int, params: DenoiseParams):
        """Immediate request, bypassing both the debounce timer and the
        unchanged-input check."""
        super().recompute_now(image, source_id, params)


class DenoiseBatchWorker(BatchWorker):
    """Denoises every combined-channel tiff already saved upstream, writing
    into `outdir` (02_denoised/)."""

    def __init__(self, paths: list[Path], outdir: Path, params: DenoiseParams):
        super().__init__(paths)
        self._outdir = outdir
        self._params = params

    def _process(self, path) -> DenoiseProcessResult:
        return denoise_and_save(path, self._outdir, self._params)


@dataclass
class DeconvolvePipelineResult:
    request_id: int
    source_id: int
    target_before: object
    target_after: object


@dataclass(frozen=True)
class DeconvolvePreviewInput:
    target: object
    pixel_size_um: float | None  # the source file's, to check the PSF against
    n_z: int | None = None  # raw z-slices summed into target, for the background
    channel: int = 1


def _new_deconvolve_worker() -> SimplePipelineWorker:
    return SimplePipelineWorker(
        lambda payload, params: run_deconvolve(
            payload.target,
            params,
            payload.pixel_size_um,
            payload.n_z,
            channel=payload.channel,
        ),
        lambda request_id, source_id, payload, after: DeconvolvePipelineResult(
            request_id, source_id, payload.target, after
        ),
    )


class DeconvolveController(DebouncedController):
    """Debounced controller for live deconvolve preview."""

    def __init__(self, debounce_ms: int = 300, parent=None):
        super().__init__(
            _new_deconvolve_worker(),
            debounce_ms=debounce_ms,
            dedupe_key_fn=lambda payload, source_id, params: (source_id, params),
            parent=parent,
        )

    def schedule(self, source: DeconvolvePreviewInput, source_id: int, params: DeconvolveParams):
        super().schedule(source, source_id, params)

    def recompute_now(
        self, source: DeconvolvePreviewInput, source_id: int, params: DeconvolveParams
    ):
        """Immediate request, bypassing both the debounce timer and the
        unchanged-input check."""
        super().recompute_now(source, source_id, params)


class DeconvolveBatchWorker(BatchWorker):
    """Deconvolves every combined-channel tiff already saved upstream
    (typically 02_denoised/ if that stage ran, else 01_reduced/), writing
    into `outdir` (03_deconvolved/)."""

    def __init__(self, paths: list[Path], outdir: Path, params: DeconvolveParams):
        super().__init__(paths)
        self._outdir = outdir
        self._params = params

    def _process(self, path) -> DeconvolveProcessResult:
        return deconvolve_and_save(path, self._outdir, self._params)


class TileBatchWorker(BatchWorker):
    """Crops every cell out of each already-segmented tiff's saved masks,
    writing one `.tiles` container per FOV under `out_dir` and appending
    each file's rows to that folder's running tile index
    (core.tiles.append_tile_index) as it goes -- so a run that's cancelled
    partway still leaves a usable, consistent index."""

    def __init__(self, paths: list[Path], out_dir: Path, params: TileParams, *, marker_channels=None):
        super().__init__(paths)
        self._out_dir = out_dir
        self._params = params
        self._marker_channels = marker_channels

    def _process(self, path) -> TileExportResult:
        result = export_tiles(path, self._out_dir, self._params, marker_channels=self._marker_channels)
        if result.success and result.records is not None:
            append_tile_index(self._out_dir, result.records, fov_ids=[Path(path).stem])
        return result


class ClassifierTrainingWorker(QObject):
    """Wraps `tileclass.training.supervised.train_classifier`. A run
    always writes its checkpoint to a session folder rather than
    tileclass's live inference slot (see `core.classify.supervised_output_dir`)
    -- promoting it there is a separate, explicit Deploy step."""

    progress = Signal(object)  # tileclass.training.supervised.TrainingProgress
    finished = Signal(object)  # tileclass.training.supervised.TrainingResult
    error = Signal(str)
    # object: the TrainingResult built from the best epoch reached before
    # cancellation, or None if cancelled before any epoch finished (nothing
    # to save) -- see `train_classifier`'s docstring.
    cancelled = Signal(object)

    def __init__(
        self,
        records,
        params: TrainingParams = TrainingParams(),
        output_dir: Path | None = None,
        backbone_weights_path=None,
        categories=None,
    ):
        super().__init__()
        self._records = list(records)
        self._params = params
        self._output_dir = output_dir
        self._backbone_weights_path = backbone_weights_path
        self._categories = categories
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    def run(self):
        try:
            result = train_classifier(
                self._records,
                params=self._params,
                progress_callback=self.progress.emit,
                cancel_check=lambda: self._cancel_requested,
                backbone_weights_path=self._backbone_weights_path,
                categories=self._categories,
                output_dir=self._output_dir,
            )
        except TrainingCancelled:
            self.cancelled.emit(None)
            return
        except Exception as exc:
            self.error.emit(str(exc))
            return
        if result.cancelled:
            self.cancelled.emit(result)
        else:
            self.finished.emit(result)


class ClassifierInferenceWorker(QObject):
    """Runs `core.classify.classify_pool` off the GUI thread -- a pooled
    inference pass can be tens of thousands of tiles across several
    projects. No cancel: it writes FOV by FOV, so there's nothing to roll
    back, and a full pass is minutes, not hours."""

    progress = Signal(int, int)  # tiles done, tiles total
    finished = Signal(object)  # core.classify.ClassifyPoolResult
    error = Signal(str)

    def __init__(self, pooled, classifier):
        super().__init__()
        self._pooled = pooled
        self._classifier = classifier

    def run(self):
        try:
            result = classify_pool(
                self._pooled, self._classifier, progress_callback=self.progress.emit
            )
        except Exception as exc:
            self.error.emit(str(exc))
            return
        self.finished.emit(result)


class ClassifierVicregWorker(QObject):
    """Wraps `tileclass.training.vicreg.pretrain_vicreg`, writing to
    `output_dir` like `ClassifierTrainingWorker` above."""

    progress = Signal(object)  # tileclass.training.vicreg.VICRegProgress
    finished = Signal(object)  # tileclass.training.vicreg.VICRegResult
    error = Signal(str)
    # object: the VICRegResult built from the best epoch reached before
    # cancellation, or None if cancelled before any epoch finished (nothing
    # to save) -- see `pretrain_vicreg`'s docstring.
    cancelled = Signal(object)

    def __init__(
        self,
        paths,
        params: VICRegParams = VICRegParams(),
        output_dir: Path | None = None,
        backbone_weights_path=None,
        eval_records=None,
    ):
        super().__init__()
        self._paths = list(paths)
        self._params = params
        self._output_dir = output_dir
        self._backbone_weights_path = backbone_weights_path
        # Annotated (path, category) pairs for the kNN checkpoint score --
        # see `pretrain_vicreg`.
        self._eval_records = list(eval_records or [])
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    def run(self):
        try:
            result = pretrain_vicreg(
                self._paths,
                params=self._params,
                progress_callback=self.progress.emit,
                cancel_check=lambda: self._cancel_requested,
                output_dir=self._output_dir,
                backbone_weights_path=self._backbone_weights_path,
                eval_records=self._eval_records,
            )
        except TrainingCancelled:
            self.cancelled.emit(None)
            return
        except Exception as exc:
            self.error.emit(str(exc))
            return
        if result.cancelled:
            self.cancelled.emit(result)
        else:
            self.finished.emit(result)
