"""Deconvolve page: optional Poisson-ML deconvolution
(`core/deconvolution`) of any selected fluorescence channels, reading from
02_denoised/ if that stage ran, else 01_reduced/, and writing into
03_deconvolved/. Reads its input/batch-selection through the shared ProjectTreePanel (see
main_window.py) rather than owning its own folder panel.

A second tab hosts the PSF Calculator (`psfkit`-backed), for producing the
PSF file this stage consumes.
"""

from pathlib import Path

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from yeastprep.core import project as project_core
from yeastprep.core.combined_tiff import (
    descriptor_labels,
    load_processed_channels,
    read_channel_descriptors,
    read_z_count,
)
from yeastprep.core.deconvolve import (
    DeconvolveParams,
    psf_spacing_problem,
    psf_wavelength,
    read_pixel_size_um,
    sibling_psfs,
)

from .. import settings
from ..common.batch_runner import BatchRunner
from ..common.preview_source_label import PreviewSourceLabel
from ..common.processing_layout import ProcessingStatus, resizable_preview, scrollable_settings
from ..deconvolve_params_panel import DeconvolveParamsPanel
from ..diagnostics.deconvolve_preview_panel import DeconvolvePreviewPanel
from ..project_tree_panel import ProjectTreePanel
from ..psf_calculator_panel import PSFCalculatorPanel
from ..worker import DeconvolveBatchWorker, DeconvolveController, DeconvolvePreviewInput
from .page_progress import PageProgress

# Deconvolve's own valid input choices -- excludes STAGE_DECONVOLVED, that's
# this stage's own output (see project_core.resolve_deconvolve_source).
_SOURCE_STAGES = (project_core.STAGE_REDUCED, project_core.STAGE_DENOISED)
_SOURCE_STAGE_LABELS = {
    project_core.STAGE_REDUCED: "01 · Reduced (2D)",
    project_core.STAGE_DENOISED: "02 · Denoised",
}


class DeconvolvePage(QWidget):
    progress_changed = Signal(object)  # PageProgress

    def __init__(self, tree_panel: ProjectTreePanel, parent=None):
        super().__init__(parent)
        self.tree_panel = tree_panel

        # "live": _last_target came from a source file about to be (or
        # just) deconvolved in this session -- params changes recompute.
        # "saved": _last_target/_output_target came from inspecting an
        # existing 03_deconvolved file -- params changes just re-render,
        # until "Do it" switches back to live.
        self._mode = "live"
        self._last_target = None
        self._output_target = None
        self._source_channels = {}
        self._output_channels = {}
        self._channel_labels = {}
        self._channel_wavelengths = {}
        self._current_path = None
        self._pixel_size_um = None  # the shown file's, for the PSF spacing check
        self._n_z = None  # the shown file's summed z-slice count, for the background
        self._source_stage = None
        self._source_generation = 0
        self._batch_root = None
        self._batch_succeeded_stems = []

        self._build_ui()
        self._wire_up()

        self.params_panel.set_params(settings.get_default_deconvolve_params())
        self._refresh_source_status()
        self._update_batch_button_state()

    # ------------------------------------------------------------------
    # UI construction

    def _build_ui(self):
        outer = QVBoxLayout(self)

        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)
        self.tabs.addTab(self._build_main_tab(), "Deconvolve")

        self.psf_calculator_panel = PSFCalculatorPanel()
        self.tabs.addTab(self.psf_calculator_panel, "PSF Calculator")

    def _build_main_tab(self) -> QWidget:
        tab = QWidget()
        row = QHBoxLayout(tab)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self._build_source_group())
        self.params_panel = DeconvolveParamsPanel()
        left_layout.addWidget(self.params_panel)
        left_layout.addStretch(1)
        row.addWidget(scrollable_settings(left))

        self.preview_panel = DeconvolvePreviewPanel()

        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        self.deconvolve_btn = QPushButton("Deconvolve && Save Selected")
        details_layout.addWidget(self.deconvolve_btn)
        self.batch_runner = BatchRunner("Batch deconvolve")
        details_layout.addWidget(self.batch_runner)

        self.status_label = ProcessingStatus("Assign a wavelength-matched PSF to each fluorescence channel.")
        details_layout.addWidget(self.status_label, 1)
        row.addWidget(resizable_preview(self.preview_panel, details), 1)

        return tab

    def _build_source_group(self) -> QGroupBox:
        group = QGroupBox("Input")
        v = QVBoxLayout(group)

        row = QHBoxLayout()
        row.addWidget(QLabel("Source stage:"))
        self.source_combo = QComboBox()
        self.source_combo.addItem("Auto (Denoised, then Reduced)", None)
        for stage in _SOURCE_STAGES:
            self.source_combo.addItem(_SOURCE_STAGE_LABELS[stage], stage)
        row.addWidget(self.source_combo, 1)
        v.addLayout(row)

        self.source_status_label = QLabel("")
        self.source_status_label.setWordWrap(True)
        v.addWidget(self.source_status_label)

        # Which single file "Do it"/auto-recompute below will act on --
        # kept in this same box (not off in the preview column) since it's
        # the third and most specific answer to "what's the input", right
        # above the button it feeds.
        self.preview_source_label = PreviewSourceLabel()
        self.preview_source_label.setWordWrap(True)
        v.addWidget(self.preview_source_label)

        return group

    # ------------------------------------------------------------------
    # Wiring

    def _wire_up(self):
        self.tree_panel.project_root_changed.connect(self._on_project_root_changed)
        self.tree_panel.project_root_changed.connect(self._update_batch_button_state)
        self.tree_panel.refreshed.connect(self._refresh_source_status)
        self.tree_panel.checked_changed.connect(self._update_batch_button_state)
        self.tree_panel.segmentation_source_changed.connect(self._refresh_source_status)
        self.tree_panel.segmentation_source_changed.connect(self._update_batch_button_state)
        self.tree_panel.refreshed.connect(self._update_batch_button_state)
        self.source_combo.currentIndexChanged.connect(self._on_source_combo_changed)

        self.controller = DeconvolveController()
        self.controller.result_ready.connect(self._on_result_ready)
        self.controller.error.connect(self._on_error)

        self.params_panel.params_changed.connect(self._on_params_changed)
        self.params_panel.params_changed.connect(self._update_batch_button_state)
        self.params_panel.preview_channel_changed.connect(self._on_preview_channel_changed)
        self.params_panel.recompute_requested.connect(self._recompute_now)
        self.params_panel.save_defaults_requested.connect(self._save_project_defaults)
        self.params_panel.reset_defaults_requested.connect(self._reset_project_defaults)
        self.deconvolve_btn.clicked.connect(self._start_batch)
        self.batch_runner.progress_changed.connect(self.progress_changed)
        self.batch_runner.progress_changed.connect(self._on_batch_progress)
        self.batch_runner.file_result.connect(self._on_batch_file_result)
        self.batch_runner.finished.connect(self._on_batch_finished)

        self.psf_calculator_panel.psf_saved.connect(self._assign_calculated_psf)
        self.params_panel.psf_chosen.connect(self._assign_sibling_psfs)
        self.psf_calculator_panel.fluorescence_channel.currentIndexChanged.connect(
            self._on_psf_calculator_channel_changed
        )
        self.params_panel.params_changed.connect(self._update_psf_target_spacing)
        self.params_panel.params_changed.connect(self._update_background_display)

    def _assign_sibling_psfs(self, path):
        channel = self.params_panel.preview_channel()
        wavelength = psf_wavelength(path)
        if wavelength is not None:
            matching = [index for index, value in self._channel_wavelengths.items() if value == wavelength]
            if matching:
                channel = channel if channel in matching else matching[0]
            elif channel in self._channel_wavelengths:
                self.params_panel.assign_psfs({})
                self.status_label.setText(f"No channel in this image matches the PSF's {wavelength:g} nm.")
                return
        self.params_panel.assign_psfs({channel: path}, replace=True)
        if not Path(path).is_file():
            return
        try:
            params = self.params_panel.params()
            unassigned = {
                index: wavelength for index, wavelength in self._channel_wavelengths.items()
                if not params.psf_for_channel(index)
            }
            assigned, ambiguous = sibling_psfs(path, unassigned)
        except OSError as exc:
            self.status_label.setText(f"Could not check the PSF folder: {exc}")
            return
        self.params_panel.assign_psfs(assigned)
        if ambiguous:
            labels = ", ".join(self._channel_labels[index] for index in ambiguous)
            self.status_label.setText(f"Multiple PSFs match {labels}. Select those files manually.")
        elif assigned:
            self.status_label.setText(f"Assigned {len(assigned)} matching PSF file(s).")

    def _assign_calculated_psf(self, path):
        self._on_psf_calculator_channel_changed()
        self.params_panel.set_psf_path(path)

    def _on_psf_calculator_channel_changed(self, _index=None):
        raw_channel = self.psf_calculator_panel.fluorescence_channel.currentData()
        if raw_channel is None:
            return
        try:
            descriptors = read_channel_descriptors(self._current_path)
        except Exception:
            return
        processed = next(
            (
                index
                for index, descriptor in enumerate(descriptors)
                if descriptor.source_index == raw_channel.index
            ),
            None,
        )
        if processed is not None:
            combo_index = self.params_panel.preview_combo.findData(processed)
            if combo_index >= 0:
                self.params_panel.preview_combo.setCurrentIndex(combo_index)

    # ------------------------------------------------------------------
    # Input stage: `source_combo`'s override (REDUCED/DENOISED) if one is
    # picked, else auto (denoised if it ran, else reduced) -- never
    # 03_deconvolved/, that's this stage's own output. The override is
    # persisted per-project (`deconvolve_source_stage`) so it's remembered
    # across launches, same as segmentation_source_stage.

    def _input_stage(self) -> str | None:
        paths = self.tree_panel.project_paths()
        if paths is None:
            return None
        source = project_core.resolve_deconvolve_source(paths, self.source_combo.currentData())
        return source.name if source is not None else None

    def _on_project_root_changed(self, root: str):
        self._clear_psf_source()
        config = project_core.load_project_config(root)
        self.params_panel.set_params(
            config.deconvolve_params if config else settings.get_default_deconvolve_params()
        )
        override = config.deconvolve_source_stage if config else None
        self.source_combo.blockSignals(True)
        idx = self.source_combo.findData(override)
        self.source_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.source_combo.blockSignals(False)
        self._refresh_source_status()

    def _on_source_combo_changed(self, _index):
        root = self.tree_panel.project_root()
        if root:
            config = project_core.load_project_config(root) or project_core.ProjectConfig()
            config.deconvolve_source_stage = self.source_combo.currentData()
            project_core.save_project_config(root, config)
        # The old preview/target belonged to whichever stage was active
        # before -- leaving it up would look like it's still the current
        # input, so it's cleared rather than left stale.
        self.controller.invalidate()
        self._mode = "live"
        self._last_target = None
        self._output_target = None
        self.preview_panel.clear()
        self.preview_source_label.clear_path()
        self._current_path = None
        self._clear_psf_source()
        self._refresh_source_status()
        self._update_batch_button_state()
        self.tree_panel.refresh()

    def _refresh_source_status(self):
        paths = self.tree_panel.project_paths()
        if paths is None:
            self.source_status_label.setText("Open a project to choose an input stage.")
            return
        stage = self._input_stage()
        if stage is None:
            override = self.source_combo.currentData()
            if override is not None:
                self.source_status_label.setText(
                    f"No files in {_SOURCE_STAGE_LABELS[override]} yet."
                )
            else:
                self.source_status_label.setText(
                    "No reduced or denoised files yet -- run Data Reduction first."
                )
            return
        n = len(self.tree_panel.all_paths_for_stage(stage))
        self.source_status_label.setText(
            f"Reading from: {_SOURCE_STAGE_LABELS[stage]}  ({n} file{'s' if n != 1 else ''})"
        )
        self._refresh_available_channels(stage)

    def _refresh_available_channels(self, stage):
        paths = self.tree_panel.all_paths_for_stage(stage)
        if not paths:
            return
        try:
            descriptors = read_channel_descriptors(paths[0])
        except Exception:
            return
        self._set_channel_options(descriptors)

    # ------------------------------------------------------------------
    # File selection -> live preview, or a saved-output inspect

    def load_selection(self, stage: str, path: str, mode: str):
        # Whatever's showing next, a preview still running (or debounced)
        # for the previous selection mustn't land on top of it.
        self.controller.invalidate()
        self._clear_psf_source()
        self.preview_source_label.set_path(path)
        self._current_path = path
        if mode == "saved":
            self._load_saved_output(path)
            return

        try:
            channels = load_processed_channels(path)
            descriptors = read_channel_descriptors(path)
        except Exception as exc:
            self.status_label.setText(f"Failed to load {path}: {exc}")
            return
        self._mode = "live"
        self._set_channels(channels, descriptors)
        self._set_pixel_size(path)
        self._source_generation += 1

        self._render_saved_preview()

        if self.params_panel.is_auto_recompute():
            self.controller.schedule(
                self._preview_input(), self._source_generation, self.params_panel.params()
            )

    def _load_saved_output(self, path: str):
        """Fast inspect path: show an already-deconvolved 03_deconvolved
        file as-is -- before = the matching source file's target channel
        (whichever stage this project currently deconvolves from), after =
        the saved output target channel -- without spending a live
        inference pass on it. Mirrors denoise_page.py's
        `_load_saved_output`."""
        paths_root = self.tree_panel.project_paths()
        input_stage = self._input_stage()
        source_dir = (
            paths_root.stage_dir(input_stage) if paths_root and input_stage else None
        )
        source_path = source_dir / f"{Path(path).stem}.tiff" if source_dir is not None else None
        try:
            output_channels = load_processed_channels(path)
            descriptors = read_channel_descriptors(path)
            if source_path is not None and source_path.exists():
                source_channels = load_processed_channels(source_path)
            else:
                source_channels = output_channels
        except Exception as exc:
            self.status_label.setText(f"Failed to load {path}: {exc}")
            return

        self._mode = "saved"
        self._set_channels(source_channels, descriptors, output_channels)
        self._set_pixel_size(path)
        self._source_generation += 1
        self._render_saved_preview()
        self.status_label.setText(
            f"{Path(path).name}: showing saved output. Click 'Do it' to tune live."
        )

    def _clear_psf_source(self):
        self._pixel_size_um = None
        self._n_z = None
        self.psf_calculator_panel.set_image_metadata_source()
        self._update_psf_target_spacing()
        self._update_background_display()

    def _set_pixel_size(self, path):
        root = self.tree_panel.project_root()
        config = project_core.load_project_config(root) if root else None
        self.psf_calculator_panel.set_image_metadata_source(
            root, path, raw_pattern=self.tree_panel.raw_pattern(),
            channels=config.channels if config else None,
        )
        try:
            self._pixel_size_um = read_pixel_size_um(path)
        except Exception:
            self._pixel_size_um = None
        try:
            self._n_z = read_z_count(path)
        except Exception:
            self._n_z = None
        self._update_psf_target_spacing()
        self._update_background_display()

    def _update_background_display(self, *_args):
        self.params_panel.show_background(self._n_z)

    def _update_psf_target_spacing(self, *_args):
        """Tell the PSF Calculator what lateral spacing a PSF for the shown
        image needs: its pixel size divided by the current zoom."""
        zoom = self.params_panel.params().zoom
        self.psf_calculator_panel.set_target_spacing(
            self._pixel_size_um / zoom if self._pixel_size_um else None, zoom=zoom
        )

    def _preview_input(self) -> DeconvolvePreviewInput:
        return DeconvolvePreviewInput(
            self._last_target,
            self._pixel_size_um,
            self._n_z,
            channel=self.params_panel.preview_channel(),
        )

    def _render_saved_preview(self):
        channel = self.params_panel.preview_channel()
        label = self._channel_labels.get(channel, "Fluorescence channel")
        self.preview_panel.set_data(self._last_target, self._output_target, label)

    def _set_channels(self, source_channels, descriptors, output_channels=None):
        self._source_channels = dict(enumerate(source_channels))
        self._output_channels = (
            {} if output_channels is None else dict(enumerate(output_channels))
        )
        self._set_channel_options(descriptors)
        self._sync_preview_channel()

    def _set_channel_options(self, descriptors):
        self._channel_labels = descriptor_labels(descriptors, fluorescence_only=True)
        self._channel_wavelengths = {
            index: descriptors[index].emission_nm for index in self._channel_labels
            if descriptors[index].emission_nm is not None
        }
        self.params_panel.set_available_channels(self._channel_labels)

    def _sync_preview_channel(self):
        channel = self.params_panel.preview_channel()
        self._last_target = self._source_channels.get(channel)
        self._output_target = self._output_channels.get(channel)

    def _on_preview_channel_changed(self, _channel: int):
        self.controller.invalidate()
        self._sync_preview_channel()
        self._source_generation += 1
        self._render_saved_preview()

    def _on_params_changed(self, params: DeconvolveParams):
        if self._last_target is None:
            return
        if self._mode == "saved":
            self._render_saved_preview()
            return
        if not self.params_panel.is_auto_recompute():
            return
        self.controller.schedule(self._preview_input(), self._source_generation, params)

    def _recompute_now(self):
        if self._last_target is None:
            return
        self._mode = "live"
        self.controller.recompute_now(
            self._preview_input(), self._source_generation, self.params_panel.params()
        )

    def _on_result_ready(self, result):
        if result.request_id != self.controller.latest_request_id():
            return  # superseded by a newer request already queued
        channel = self.params_panel.preview_channel()
        self.preview_panel.set_data(
            result.target_before,
            result.target_after,
            self._channel_labels.get(channel, "Fluorescence channel"),
        )

    def _on_error(self, message: str):
        self.status_label.setText(f"Deconvolve error: {message}")

    # ------------------------------------------------------------------
    # Project-scoped defaults

    def _save_project_defaults(self):
        root = self.tree_panel.project_root()
        if not root:
            QMessageBox.warning(self, "yeastprep", "Open a project first.")
            return
        config = project_core.load_project_config(root) or project_core.ProjectConfig()
        config.deconvolve_params = self.params_panel.params()
        project_core.save_project_config(root, config)
        self.status_label.setText("Saved as project defaults.")

    def _reset_project_defaults(self):
        root = self.tree_panel.project_root()
        config = project_core.load_project_config(root) if root else None
        if config:
            self.params_panel.set_params(config.deconvolve_params)
        else:
            self.params_panel.set_params(settings.get_default_deconvolve_params())

    # ------------------------------------------------------------------
    # Batch deconvolve

    def _update_batch_button_state(self, *_args):
        paths_root = self.tree_panel.project_paths()
        input_stage = self._input_stage() if paths_root else None
        checked = (
            self.tree_panel.checked_paths_for_stage(input_stage) if input_stage else []
        )
        running = self.batch_runner.is_running()
        params = self.params_panel.params()
        ready = bool(params.channels) if params.enabled else True
        self.deconvolve_btn.setEnabled(bool(checked) and ready and not running)
        if running:
            self.deconvolve_btn.setToolTip("A batch is already running -- see the progress bar.")
        elif paths_root is None:
            self.deconvolve_btn.setToolTip("Open a project first.")
        elif input_stage is None:
            self.deconvolve_btn.setToolTip(
                "No reduced (2D) tiffs found. Run Data Reduction (and optionally Denoise) first."
            )
        elif not checked:
            self.deconvolve_btn.setToolTip("Check at least one file in the tree to deconvolve.")
        elif params.enabled and not params.channels:
            self.deconvolve_btn.setToolTip("Check at least one fluorescence channel.")
        else:
            self.deconvolve_btn.setToolTip("")

    def _start_batch(self):
        if self.batch_runner.is_running():
            return
        paths_root = self.tree_panel.project_paths()
        input_stage = self._input_stage()
        paths = [Path(p) for p in self.tree_panel.checked_paths_for_stage(input_stage)]
        if paths_root is None or not paths:
            return

        params = self.params_panel.params()
        layout_problem = self._channel_layout_problem(paths)
        if layout_problem:
            QMessageBox.warning(self, "yeastprep", layout_problem)
            return
        problem = self._psf_spacing_problem_for(paths, params)
        if problem:
            QMessageBox.warning(self, "yeastprep", problem)
            return

        self._source_stage = input_stage
        self._batch_root = str(paths_root.root)
        self._batch_succeeded_stems = []
        self.batch_runner.start(DeconvolveBatchWorker(paths, paths_root.deconvolved, params))
        self._update_batch_button_state()

    @staticmethod
    def _channel_layout_problem(paths) -> str | None:
        try:
            expected = read_channel_descriptors(paths[0])
            mismatch = next(
                (path for path in paths[1:] if read_channel_descriptors(path) != expected),
                None,
            )
        except Exception as exc:
            return f"Can't read the selected channel layout: {exc}"
        if mismatch is not None:
            return (
                f"{mismatch.name} has a different channel order from {paths[0].name}. "
                "Use one consistent acquisition layout per batch."
            )
        return None

    @staticmethod
    def _psf_spacing_problem_for(paths, params: DeconvolveParams) -> str | None:
        """Check the PSF against every checked file's pixel size up front
        (tags only, cheap), rather than letting each file fail in turn."""
        if not params.enabled:
            return None
        for channel in params.channels:
            psf_path = params.psf_for_channel(channel)
            if not psf_path:
                return f"Assign a PSF file to channel {channel} before running the batch."
            try:
                psf_pixel = read_pixel_size_um(psf_path)
            except Exception as exc:
                return f"Can't read the PSF for channel {channel}: {exc}"
            for path in paths:
                try:
                    image_pixel = read_pixel_size_um(path)
                except Exception:
                    continue  # unreadable files fail on their own in the batch
                problem = psf_spacing_problem(psf_pixel, image_pixel, params.zoom)
                if problem:
                    return f"Channel {channel}, {path.name}: {problem}"
        return None

    def _on_batch_progress(self, progress: PageProgress):
        if progress.active and progress.message:
            self.batch_runner.progress_bar.setFormat("%v/%m")
            self.status_label.setText(
                f"Deconvolving {progress.message} ({progress.done}/{progress.total})"
            )

    def _on_batch_file_result(self, result):
        self.tree_panel.mark_result(self._source_stage, result.path, result.success, result.error)
        if result.success:
            self._batch_succeeded_stems.append(result.path.stem)
            self.status_label.setText(f"{result.path.name}: saved to {result.output_path}")
        else:
            self.status_label.setText(f"{result.path.name}: {result.error}")

    def _on_batch_finished(self, outcome):
        self._update_batch_button_state()
        self.status_label.setText(outcome.summary())
        project_core.mark_stage_run(
            self._batch_root, project_core.STAGE_DECONVOLVED, self._batch_succeeded_stems
        )
        self.tree_panel.refresh()

    def busy_description(self) -> str | None:
        return self.batch_runner.describe_running()

    # ------------------------------------------------------------------

    def shutdown(self):
        settings.set_default_deconvolve_params(self.params_panel.params())
        self.psf_calculator_panel.shutdown()
        self.controller.shutdown()
        self.batch_runner.shutdown()
