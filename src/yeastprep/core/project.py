"""Single-project folder layout: the project root IS the folder holding the
raw 3D stacks (`raw_pattern` glob, e.g. `*.ims`) -- there is no separate
"raw input folder" picker. Numbered stage subfolders live right alongside
those raw files in the same root.

    <project_root>/
      <stem>.ims / .czi / .nd2   raw multi-channel Z-stacks (untouched)
      01_reduced/        <stem>.tiff   float32, 2ch (CYX): [brightfield, target]
      02_denoised/       <stem>.tiff   float32, 2ch         -- optional stage
      03_deconvolved/    <stem>.tiff   float32, 2ch         -- optional stage
      (the target stays float32 counts at every stage -- raw sums, then
      background-free after deconvolution -- and is never min-max
      rescaled, so a zinger can't crush dim cells; contrast is set by
      percentile at tile export. Brightfield is uint16 values throughout)
      05_tiles/          <fov>.tiles  packed 8-bit 3ch cell crops (see
                         tileclass/tile_container.py) + tile_index.csv

Segmentation has no numbered folder of its own: cellpose's own GUI needs
`_seg.npy` sitting directly next to the image it corrects
(core/segmentation.py's `seg_npy_path`), so masks are always written in
the `.cellpose_bf/` subfolder of whichever stage folder is currently the
segmentation source, alongside the brightfield-only companion tiffs
cellpose's GUI actually opens (core/combined_tiff.py's
`write_brightfield_tiff` -- cellpose 4's SAM model dropped channel
selection, so it can't be pointed at the 2-channel tiffs directly) -- see
`resolve_2d_source`/`segmentation_mask_dir`. The numbering deliberately
skips "04" so the visible numbering still communicates that there's a 4th
conceptual stage even though it produces no folder of its own.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .channels import ChannelSelection
from .combined_tiff import CELLPOSE_GUI_SUBDIR
from .deconvolve import DeconvolveParams
from .denoise import DenoiseParams
from .fs_status import is_hidden, list_visible
from .direct_input import DirectInputParams
from .pipeline import DEFAULT_CHANNELS, FlattenFieldParams
from .segmentation import SegmentationParams
from .tiles import TileParams
from .volume_processing import VolumeParams

STAGE_DIRECT = "00_direct"
STAGE_VOLUME = "00_volume_views"
STAGE_REDUCED = "01_reduced"
STAGE_DENOISED = "02_denoised"
STAGE_DECONVOLVED = "03_deconvolved"
STAGE_TILES = "05_tiles"

# Downstream-to-upstream priority for "the" 2D source feeding Segmentation /
# Tile Generation -- whichever of these is non-empty and most downstream wins.
STAGE_PRIORITY = (STAGE_DECONVOLVED, STAGE_DENOISED, STAGE_REDUCED)

_CONFIG_NAME = ".yeastprep_project.json"


@dataclass
class ProjectPaths:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root)

    @property
    def reduced(self) -> Path:
        return self.root / STAGE_REDUCED

    @property
    def denoised(self) -> Path:
        return self.root / STAGE_DENOISED

    @property
    def deconvolved(self) -> Path:
        return self.root / STAGE_DECONVOLVED

    @property
    def tiles(self) -> Path:
        return self.root / STAGE_TILES

    @property
    def config_path(self) -> Path:
        return self.root / _CONFIG_NAME

    def stage_dir(self, stage: str) -> Path:
        return self.root / stage


def _has_tiffs(folder: Path) -> bool:
    return bool(list_visible(folder, "*.tiff"))


def upstream_2d_stage(paths: ProjectPaths, stages: tuple[str, ...]) -> Path | None:
    """The most-downstream non-empty stage folder among `stages`, in the
    order given. Used both by `resolve_2d_source` (Segmentation/Tile
    Generation's input, any of the three 2D stages) and by the Deconvolve
    stage (its own input is 02_denoised/ if that ran, else 01_reduced/ --
    never 03_deconvolved/, that's its own output)."""
    for stage in stages:
        candidate = paths.stage_dir(stage)
        if _has_tiffs(candidate):
            return candidate
    return None


def resolve_2d_source(paths: ProjectPaths, override: str | None = None) -> Path | None:
    """The 2D-image folder Segmentation/Tile Generation should read from:
    `override` (a STAGE_* name) if given, else the most downstream
    non-empty stage folder (deconvolved > denoised > reduced), else None
    if nothing has been produced yet."""
    if override is not None:
        candidate = paths.stage_dir(override)
        if override in (STAGE_DIRECT, STAGE_VOLUME):
            return candidate  # explicitly selected, before the first direct segmentation
        return candidate if _has_tiffs(candidate) else None
    return upstream_2d_stage(paths, STAGE_PRIORITY)


_DECONVOLVE_STAGE_PRIORITY = (STAGE_DENOISED, STAGE_REDUCED)


def resolve_deconvolve_source(paths: ProjectPaths, override: str | None = None) -> Path | None:
    """The 2D-image folder Deconvolve should read from: `override` (REDUCED
    or DENOISED) if given and non-empty, else denoised-if-it-ran else
    reduced. Mirrors `resolve_2d_source` but excludes DECONVOLVED from the
    candidates -- that's this stage's own output, never a valid input."""
    if override is not None:
        candidate = paths.stage_dir(override)
        return candidate if _has_tiffs(candidate) else None
    return upstream_2d_stage(paths, _DECONVOLVE_STAGE_PRIORITY)


def segmentation_mask_dir(
    paths: ProjectPaths, segmentation_source_stage: str | None
) -> Path | None:
    """Whichever `.cellpose_bf/` subfolder currently holds (or should hold)
    `_seg.npy` sidecars: inside the project config's recorded
    `segmentation_source_stage` if set, else inside whichever folder
    `resolve_2d_source` would currently pick."""
    if segmentation_source_stage is not None:
        stage_dir = paths.stage_dir(segmentation_source_stage)
    else:
        stage_dir = resolve_2d_source(paths)
    return stage_dir / CELLPOSE_GUI_SUBDIR if stage_dir is not None else None


@dataclass
class FileStatus:
    exists: bool
    up_to_date: bool  # only meaningful when exists and an upstream dir was given
    # False only when an upstream_dir was given to stage_file_status but it
    # was empty/missing -- distinguishes "can't verify, producer's likely
    # archived elsewhere" from a genuine per-file staleness signal. Always
    # True when no upstream_dir was given at all.
    upstream_available: bool = True


def find_stage_output(stage_dir: Path, source_path) -> Path | None:
    """Single-file convenience over `stage_file_status`: has `source_path`
    already been produced into `stage_dir` (matched by stem), with the
    output still newer than the source? Returns the output path if so,
    else None. Handy in a UI click handler where re-globbing the whole
    folder just to check one file would be wasteful."""
    source_path = Path(source_path)
    output_path = stage_dir / f"{source_path.stem}.tiff"
    if not (source_path.exists() and output_path.exists()):
        return None
    if output_path.stat().st_mtime >= source_path.stat().st_mtime:
        return output_path
    return None


def stage_file_status(
    stage_dir: Path, upstream_dir: Path | None = None
) -> dict[str, FileStatus]:
    """FOV-stem -> FileStatus for every `<stem>.tiff` in `stage_dir`,
    optionally comparing mtimes against a same-stem file in `upstream_dir`
    (matched by stem rather than full name, since an upstream folder can
    hold a different extension -- e.g. 01_reduced/'s raw upstream is
    `*.ims`/`*.czi`/`*.nd2`, not `*.tiff`). Generalizes the near-duplicate
    mtime checks that used to live as `pipeline.find_processed_output` /
    `enhancement.find_enhanced_output` into the one place the tree widget
    needs."""
    statuses: dict[str, FileStatus] = {}
    if not stage_dir.is_dir():
        return statuses

    own_paths = list_visible(stage_dir, "*.tiff")

    upstream_by_stem: dict[str, Path] = {}
    if upstream_dir is not None and upstream_dir.is_dir():
        for upstream_path in upstream_dir.iterdir():
            if upstream_path.is_file() and not is_hidden(upstream_path):
                upstream_by_stem[upstream_path.stem] = upstream_path

    # Whether the upstream dir has *anything relevant* -- deliberately not
    # "has any file at all": `upstream_dir` can be the project root itself
    # (01_reduced/'s upstream), which also holds the config sidecar,
    # `.DS_Store`, other stage folders, etc., none of
    # which will ever share a stem with a real FOV file. Intersecting on
    # stem is what tells "raw stacks archived off this computer" (no
    # overlap at all) apart from "raw stacks still here" (full or partial
    # overlap), regardless of incidental files sitting alongside them.
    own_stems = {p.stem for p in own_paths}
    upstream_available = upstream_dir is None or bool(set(upstream_by_stem) & own_stems)

    for path in own_paths:
        if upstream_dir is None or not upstream_available:
            up_to_date = True
        else:
            upstream_path = upstream_by_stem.get(path.stem)
            up_to_date = (
                upstream_path is not None
                and path.stat().st_mtime >= upstream_path.stat().st_mtime
            )
        statuses[path.stem] = FileStatus(
            exists=True, up_to_date=up_to_date, upstream_available=upstream_available
        )
    return statuses


def segmentation_file_status(mask_dir: Path) -> dict[str, FileStatus]:
    """FOV-stem -> FileStatus for every `<stem>_seg.npy` sidecar in
    `mask_dir` (a stage folder's `.cellpose_bf/`), up to date when newer
    than the stage's own `<stem>.tiff` one folder up -- the image the masks
    were computed from. Not the brightfield copy sitting next to the mask:
    segmentation rewrites that copy right before writing the mask, and
    opening the folder in Cellpose's GUI refreshes it, so its mtime says
    nothing about whether the stage image changed since segmenting."""
    statuses: dict[str, FileStatus] = {}
    if not mask_dir.is_dir():
        return statuses
    for seg_path in list_visible(mask_dir, "*_seg.npy"):
        stem = seg_path.name[: -len("_seg.npy")]
        source_path = mask_dir.parent / f"{stem}.tiff"
        up_to_date = (
            source_path.exists() and seg_path.stat().st_mtime >= source_path.stat().st_mtime
        )
        statuses[stem] = FileStatus(exists=True, up_to_date=up_to_date)
    return statuses


# ----------------------------------------------------------------------
# Project-level config sidecar: .yeastprep_project.json
#
# Replaces the four separate per-folder sidecars (folder_config.py,
# segmentation_folder_config.py, enhance_folder_config.py,
# tile_folder_config.py) with one file at the project root -- there's only
# ever one folder tree to scope config to now.
# ----------------------------------------------------------------------


@dataclass
class ProjectConfig:
    raw_pattern: str = "*.ims"
    channels: ChannelSelection = field(default_factory=lambda: DEFAULT_CHANNELS)
    flatten_params: FlattenFieldParams = field(default_factory=FlattenFieldParams)
    denoise_params: DenoiseParams = field(default_factory=DenoiseParams)
    deconvolve_params: DeconvolveParams = field(default_factory=DeconvolveParams)
    segmentation_params: SegmentationParams = field(default_factory=SegmentationParams)
    tile_params: TileParams = field(default_factory=TileParams)
    segmentation_source_stage: str | None = None
    direct_input_params: DirectInputParams = field(default_factory=DirectInputParams)
    volume_params: VolumeParams = field(default_factory=VolumeParams)
    # Override for Deconvolve's own input stage (REDUCED or DENOISED) --
    # None means "auto: denoised if it ran, else reduced" (see
    # `resolve_deconvolve_source`). Separate from `segmentation_source_stage`
    # since Deconvolve's valid choices exclude DECONVOLVED itself (that's
    # its own output), unlike Segmentation/Tile Generation's.
    deconvolve_source_stage: str | None = None
    # stage -> {"last_run": iso timestamp, "files": [stems processed]}
    stage_runs: dict[str, dict] = field(default_factory=dict)
    # 02_denoised file stem -> channels (0=brightfield, 1=target) actually
    # denoised for it, as of the most recent successful
    # batch that touched it -- denoise_and_save merges per-channel
    # (core/denoise.py), so a file existing in 02_denoised/ doesn't by
    # itself say which channel(s) inside it were ever denoised versus just
    # carried over raw from the untouched channel. Lets the tree panel show
    # a half-circle (one channel done) apart from a full one (both).
    denoise_channels_done: dict[str, list[int]] = field(default_factory=dict)


def _flatten_params_from_dict(data: dict, defaults: FlattenFieldParams) -> FlattenFieldParams:
    return FlattenFieldParams(
        num_tiles_y=int(data.get("num_tiles_y", defaults.num_tiles_y)),
        num_tiles_x=int(data.get("num_tiles_x", defaults.num_tiles_x)),
        inverted_variance_prominence=float(
            data.get("inverted_variance_prominence", defaults.inverted_variance_prominence)
        ),
        poly_degree=tuple(data.get("poly_degree", list(defaults.poly_degree))),
        offset_um=float(data.get("offset_um", defaults.offset_um)),
        crop_border_percent=int(data.get("crop_border_percent", defaults.crop_border_percent)),
    )


def _denoise_params_from_dict(data: dict, defaults: DenoiseParams) -> DenoiseParams:
    # Projects saved before per-image denoising have channel/checkpoint_path/
    # tta here instead; those mean nothing now, so they fall back to defaults.
    return DenoiseParams(
        channels=tuple(int(c) for c in data.get("channels", defaults.channels)),
        steps=int(data.get("steps", defaults.steps)),
    )


def _deconvolve_params_from_dict(data: dict, defaults: DeconvolveParams) -> DeconvolveParams:
    legacy_psf = data.get("psf_path", defaults.psf_path) or None
    psf_paths = {
        int(channel): str(path)
        for channel, path in data.get("psf_paths", {}).items()
        if path
    }
    if legacy_psf and 1 not in psf_paths:
        psf_paths[1] = legacy_psf
    return DeconvolveParams(
        enabled=bool(data.get("enabled", defaults.enabled)),
        channels=tuple(int(c) for c in data.get("channels", defaults.channels)),
        psf_paths=psf_paths,
        psf_path=legacy_psf,
        zoom=float(data.get("zoom", defaults.zoom)),
        camera_offset=float(data.get("camera_offset", defaults.camera_offset)),
        background=float(data.get("background", defaults.background)),
        num_iter=int(data.get("num_iter", defaults.num_iter)),
    )


def _segmentation_params_from_dict(
    data: dict, defaults: SegmentationParams
) -> SegmentationParams:
    return SegmentationParams(
        model_path=data.get("model_path", defaults.model_path) or None,
        diameter=float(data.get("diameter", defaults.diameter)),
        flow_threshold=float(data.get("flow_threshold", defaults.flow_threshold)),
        cellprob_threshold=float(data.get("cellprob_threshold", defaults.cellprob_threshold)),
        remove_edge_masks=bool(data.get("remove_edge_masks", defaults.remove_edge_masks)),
    )


def _tile_params_from_dict(data: dict, defaults: TileParams) -> TileParams:
    return TileParams(
        size=int(data.get("size", defaults.size)),
        contrast_lo_pct=float(data.get("contrast_lo_pct", defaults.contrast_lo_pct)),
        contrast_hi_pct=float(data.get("contrast_hi_pct", defaults.contrast_hi_pct)),
    )


def load_project_config(root) -> ProjectConfig | None:
    """The project's saved config, or None if there isn't one -- or if the
    file exists but can't be parsed. In that second case the next
    `save_project_config` backs the unreadable file up before writing (see
    there), so a caller's usual `load_project_config(root) or
    ProjectConfig()` fallback can't silently erase it."""
    path = ProjectPaths(root).config_path
    if not path.exists():
        return None
    try:
        return _config_from_dict(json.loads(path.read_text()))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _config_from_dict(data: dict) -> ProjectConfig:
    defaults = ProjectConfig()

    channels_raw = data.get("channels")
    channels = (
        ChannelSelection(
            brightfield=int(channels_raw["brightfield"]),
            projection=int(channels_raw["projection"]),
        )
        if channels_raw
        else defaults.channels
    )

    direct = data.get("direct_input_params", {})
    volume = data.get("volume_params", {})
    volume_defaults = VolumeParams()
    return ProjectConfig(
        raw_pattern=data.get("raw_pattern", defaults.raw_pattern),
        channels=channels,
        flatten_params=_flatten_params_from_dict(
            data.get("flatten_params", {}), defaults.flatten_params
        ),
        denoise_params=_denoise_params_from_dict(
            data.get("denoise_params", {}), defaults.denoise_params
        ),
        deconvolve_params=_deconvolve_params_from_dict(
            data.get("deconvolve_params", {}), defaults.deconvolve_params
        ),
        segmentation_params=_segmentation_params_from_dict(
            data.get("segmentation_params", {}), defaults.segmentation_params
        ),
        tile_params=_tile_params_from_dict(data.get("tile_params", {}), defaults.tile_params),
        segmentation_source_stage=data.get("segmentation_source_stage"),
        direct_input_params=DirectInputParams(
            channel=int(direct["channel"]) if direct.get("channel") is not None else None,
            z_view=direct.get("z_view", "middle"),
            slice_number=int(direct.get("slice_number", 1)),
        ),
        volume_params=VolumeParams(
            denoise_channels=tuple(int(index) for index in volume.get("denoise_channels", ())),
            psf_paths=tuple((int(index), str(path)) for index, path in volume.get("psf_paths", ())),
            signatures=tuple(tuple(signature) for signature in volume.get("signatures", ())),
            steps=int(volume.get("steps", volume_defaults.steps)),
            camera_offset=float(volume.get("camera_offset", volume_defaults.camera_offset)),
            background=float(volume.get("background", volume_defaults.background)),
            num_iter=int(volume.get("num_iter", volume_defaults.num_iter)),
        ),
        deconvolve_source_stage=data.get("deconvolve_source_stage"),
        stage_runs=data.get("stage_runs", {}),
        denoise_channels_done={
            stem: [int(c) for c in channels]
            for stem, channels in data.get("denoise_channels_done", {}).items()
        },
    )


def _back_up_unreadable_config(path: Path):
    """Move an existing-but-unparseable config aside (to
    `.yeastprep_project.json.unreadable-<timestamp>`) instead of letting a
    save overwrite it with whatever defaults the caller fell back to --
    it's most likely a hand edit gone wrong or a half-written file, and
    still holds every saved param and run record worth recovering."""
    if not path.exists():
        return
    try:
        _config_from_dict(json.loads(path.read_text()))
        return
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path.replace(path.with_name(f"{path.name}.unreadable-{stamp}"))


def save_project_config(root, config: ProjectConfig):
    """Write `config` to the project's sidecar. Atomic (temp file +
    rename), so a crash mid-write can't leave a truncated file behind; an
    existing file that can't be parsed is backed up first rather than
    overwritten (see `_back_up_unreadable_config`)."""
    path = ProjectPaths(root).config_path
    path.parent.mkdir(parents=True, exist_ok=True)
    _back_up_unreadable_config(path)
    data = {
        "raw_pattern": config.raw_pattern,
        "channels": {
            "brightfield": config.channels.brightfield,
            "projection": config.channels.projection,
        },
        "flatten_params": {
            "num_tiles_y": config.flatten_params.num_tiles_y,
            "num_tiles_x": config.flatten_params.num_tiles_x,
            "inverted_variance_prominence": config.flatten_params.inverted_variance_prominence,
            "poly_degree": list(config.flatten_params.poly_degree),
            "offset_um": config.flatten_params.offset_um,
            "crop_border_percent": config.flatten_params.crop_border_percent,
        },
        "denoise_params": {
            "channels": list(config.denoise_params.channels),
            "steps": config.denoise_params.steps,
        },
        "deconvolve_params": {
            "enabled": config.deconvolve_params.enabled,
            "psf_path": config.deconvolve_params.psf_for_channel(1) or "",
            "channels": list(config.deconvolve_params.channels),
            "psf_paths": {
                str(channel): path
                for channel, path in config.deconvolve_params.psf_paths.items()
                if path
            },
            "zoom": config.deconvolve_params.zoom,
            "camera_offset": config.deconvolve_params.camera_offset,
            "background": config.deconvolve_params.background,
            "num_iter": config.deconvolve_params.num_iter,
        },
        "segmentation_params": {
            "model_path": config.segmentation_params.model_path or "",
            "diameter": config.segmentation_params.diameter,
            "flow_threshold": config.segmentation_params.flow_threshold,
            "cellprob_threshold": config.segmentation_params.cellprob_threshold,
            "remove_edge_masks": config.segmentation_params.remove_edge_masks,
        },
        "tile_params": {
            "size": config.tile_params.size,
            "contrast_lo_pct": config.tile_params.contrast_lo_pct,
            "contrast_hi_pct": config.tile_params.contrast_hi_pct,
        },
        "segmentation_source_stage": config.segmentation_source_stage,
        "direct_input_params": {
            "channel": config.direct_input_params.channel,
            "z_view": config.direct_input_params.z_view,
            "slice_number": config.direct_input_params.slice_number,
        },
        "volume_params": asdict(config.volume_params),
        "deconvolve_source_stage": config.deconvolve_source_stage,
        "stage_runs": config.stage_runs,
        "denoise_channels_done": {
            stem: sorted(channels) for stem, channels in config.denoise_channels_done.items()
        },
    }
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2))
    tmp_path.replace(path)


def mark_stage_run(root, stage: str, files_processed: list[str]):
    """Record a batch run's completion for `stage` -- last_run timestamp +
    accumulated set of processed file stems, merged into whatever
    `stage_runs` already exists rather than overwritten (matches the old
    per-folder sidecars' `files_processed` accumulation)."""
    config = load_project_config(root) or ProjectConfig()
    existing = config.stage_runs.get(stage, {})
    all_processed = set(existing.get("files", []))
    all_processed.update(files_processed)
    config.stage_runs[stage] = {
        "last_run": datetime.now(timezone.utc).isoformat(),
        "files": sorted(all_processed),
    }
    save_project_config(root, config)


def mark_denoise_channels(root, channels, stems: list[str]):
    """Record that `channels` were actually denoised (not just carried
    over) for each of `stems`, merged into whatever
    `denoise_channels_done` already has for that stem -- so denoising
    channel 0 today and channel 1 tomorrow accumulates to "both done"
    rather than the later run clobbering the earlier one's record."""
    config = load_project_config(root) or ProjectConfig()
    done = config.denoise_channels_done
    for stem in stems:
        done[stem] = sorted(set(done.get(stem, [])) | set(channels))
    save_project_config(root, config)
