"""Cross-session app state: recent folders, default parameters, window
geometry. Backed by QSettings -- no prior convention in this repo to
follow (tileclass persists folder-scoped state only, via sidecar files;
see data/annotations.py), but QSettings is the standard Qt mechanism for
this kind of app-global, not-folder-scoped state.
"""

import json

from qtpy.QtCore import QByteArray, QSettings

from yeastprep.core.channels import ChannelSelection
from yeastprep.core.deconvolve import DeconvolveParams
from yeastprep.core.denoise import DenoiseParams
from yeastprep.core.pipeline import FlattenFieldParams
from yeastprep.core.segmentation import SegmentationParams
from yeastprep.core.tiles import TileParams

_ORG = "BurgessLab"
_APP = "YeastTiles-yeastprep"
_MAX_RECENT = 10


def _settings() -> QSettings:
    return QSettings(_ORG, _APP)


def _recent(key: str) -> list[str]:
    return _as_list(_settings().value(key, []))


def _add_recent(key: str, path: str):
    entries = [path] + [p for p in _recent(key) if p != path]
    _settings().setValue(key, entries[:_MAX_RECENT])


def get_recent_project_roots() -> list[str]:
    return _recent("recent_project_roots")


def add_recent_project_root(path: str):
    _add_recent("recent_project_roots", path)


def remove_recent_project_root(path: str):
    _settings().setValue(
        "recent_project_roots", [p for p in _recent("recent_project_roots") if p != path]
    )


def get_default_params() -> FlattenFieldParams:
    s = _settings()
    s.beginGroup("default_params")
    params = FlattenFieldParams(
        num_tiles_y=int(s.value("num_tiles_y", FlattenFieldParams().num_tiles_y)),
        num_tiles_x=int(s.value("num_tiles_x", FlattenFieldParams().num_tiles_x)),
        inverted_variance_prominence=float(
            s.value(
                "inverted_variance_prominence",
                FlattenFieldParams().inverted_variance_prominence,
            )
        ),
        poly_degree=(
            int(s.value("poly_degree_x", 2)),
            int(s.value("poly_degree_y", 2)),
        ),
        offset_um=float(s.value("offset_um", FlattenFieldParams().offset_um)),
    )
    s.endGroup()
    return params


def set_default_params(params: FlattenFieldParams):
    s = _settings()
    s.beginGroup("default_params")
    s.setValue("num_tiles_y", params.num_tiles_y)
    s.setValue("num_tiles_x", params.num_tiles_x)
    s.setValue("inverted_variance_prominence", params.inverted_variance_prominence)
    s.setValue("poly_degree_x", params.poly_degree[0])
    s.setValue("poly_degree_y", params.poly_degree[1])
    s.setValue("offset_um", params.offset_um)
    s.endGroup()


def get_default_channels() -> ChannelSelection | None:
    s = _settings()
    bf = s.value("default_channels/brightfield")
    proj = s.value("default_channels/projection")
    if bf is None or proj is None:
        return None
    return ChannelSelection(brightfield=int(bf), projection=int(proj))


def set_default_channels(channels: ChannelSelection):
    s = _settings()
    s.setValue("default_channels/brightfield", channels.brightfield)
    s.setValue("default_channels/projection", channels.projection)


_DEFAULT_ROLE_COLORMAPS = {"brightfield": "gray", "target": "Green"}


def get_channel_colormap(role: str) -> str:
    """Last colormap the user (or the raw-stack view's auto-assignment)
    picked for the brightfield/target role, so PreviewPage's
    composite -- which has no per-file channel metadata of its own to
    auto-assign colors from, see combine_channels -- can match whatever
    the Raw Stack tab is showing instead of picking its own colors."""
    return _settings().value(
        f"channel_colormaps/{role}", _DEFAULT_ROLE_COLORMAPS.get(role, "White")
    )


def set_channel_colormap(role: str, name: str):
    _settings().setValue(f"channel_colormaps/{role}", name)


def get_default_segmentation_params() -> SegmentationParams:
    s = _settings()
    s.beginGroup("default_segmentation_params")
    defaults = SegmentationParams()
    model_path = s.value("model_path", defaults.model_path)
    params = SegmentationParams(
        model_path=model_path or None,
        diameter=float(s.value("diameter", defaults.diameter)),
        flow_threshold=float(s.value("flow_threshold", defaults.flow_threshold)),
        cellprob_threshold=float(
            s.value("cellprob_threshold", defaults.cellprob_threshold)
        ),
        remove_edge_masks=_as_bool(
            s.value("remove_edge_masks", defaults.remove_edge_masks)
        ),
    )
    s.endGroup()
    return params


def set_default_segmentation_params(params: SegmentationParams):
    s = _settings()
    s.beginGroup("default_segmentation_params")
    s.setValue("model_path", params.model_path or "")
    s.setValue("diameter", params.diameter)
    s.setValue("flow_threshold", params.flow_threshold)
    s.setValue("cellprob_threshold", params.cellprob_threshold)
    s.setValue("remove_edge_masks", params.remove_edge_masks)
    s.endGroup()


def get_default_denoise_params() -> DenoiseParams:
    s = _settings()
    s.beginGroup("default_denoise_params")
    defaults = DenoiseParams()
    params = DenoiseParams(
        channels=tuple(int(c) for c in _as_list(s.value("channels", list(defaults.channels)))),
        steps=int(s.value("steps", defaults.steps)),
    )
    s.endGroup()
    return params


def set_default_denoise_params(params: DenoiseParams):
    s = _settings()
    s.beginGroup("default_denoise_params")
    s.setValue("channels", [str(c) for c in params.channels])
    s.setValue("steps", params.steps)
    s.endGroup()


def get_default_deconvolve_params() -> DeconvolveParams:
    s = _settings()
    s.beginGroup("default_deconvolve_params")
    defaults = DeconvolveParams()
    legacy_psf = s.value("psf_path", defaults.psf_path) or None
    try:
        psf_paths = {
            int(channel): str(path)
            for channel, path in json.loads(s.value("psf_paths", "{}") or "{}").items()
            if path
        }
    except (TypeError, ValueError, json.JSONDecodeError):
        psf_paths = {}
    if legacy_psf and 1 not in psf_paths:
        psf_paths[1] = legacy_psf
    params = DeconvolveParams(
        enabled=_as_bool(s.value("enabled", defaults.enabled)),
        channels=tuple(
            int(c) for c in _as_list(s.value("channels", list(defaults.channels)))
        ),
        psf_paths=psf_paths,
        psf_path=legacy_psf,
        zoom=float(s.value("zoom", defaults.zoom)),
        camera_offset=float(s.value("camera_offset", defaults.camera_offset)),
        background=float(s.value("background", defaults.background)),
        num_iter=int(s.value("num_iter", defaults.num_iter)),
    )
    s.endGroup()
    return params


def set_default_deconvolve_params(params: DeconvolveParams):
    s = _settings()
    s.beginGroup("default_deconvolve_params")
    s.setValue("enabled", params.enabled)
    s.setValue("channels", [str(c) for c in params.channels])
    s.setValue("psf_paths", json.dumps(params.psf_paths))
    s.setValue("psf_path", params.psf_for_channel(1) or "")
    s.setValue("zoom", params.zoom)
    s.setValue("camera_offset", params.camera_offset)
    s.setValue("background", params.background)
    s.setValue("num_iter", params.num_iter)
    s.endGroup()


def get_default_tile_params() -> TileParams:
    s = _settings()
    s.beginGroup("default_tile_params")
    defaults = TileParams()
    params = TileParams(
        size=int(s.value("size", defaults.size)),
        contrast_lo_pct=float(s.value("contrast_lo_pct", defaults.contrast_lo_pct)),
        contrast_hi_pct=float(s.value("contrast_hi_pct", defaults.contrast_hi_pct)),
    )
    s.endGroup()
    return params


def set_default_tile_params(params: TileParams):
    s = _settings()
    s.beginGroup("default_tile_params")
    s.setValue("size", params.size)
    s.setValue("contrast_lo_pct", params.contrast_lo_pct)
    s.setValue("contrast_hi_pct", params.contrast_hi_pct)
    s.endGroup()


def _as_bool(value) -> bool:
    # QSettings round-trips bools as the string "true"/"false" on some
    # platforms (INI-backed backends) instead of native bool.
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def save_window_geometry(window):
    _settings().setValue("window_geometry", window.saveGeometry())


def restore_window_geometry(window):
    geometry = _settings().value("window_geometry")
    if isinstance(geometry, QByteArray):
        window.restoreGeometry(geometry)


def save_splitter_state(key: str, splitter):
    _settings().setValue(f"splitter_state/{key}", splitter.saveState())


def restore_splitter_state(key: str, splitter) -> bool:
    """Restores a previously saved sash position for `splitter`, if any --
    returns whether a saved state was actually found/applied, so callers
    can fall back to their own default `setSizes(...)` on a first run."""
    state = _settings().value(f"splitter_state/{key}")
    if isinstance(state, QByteArray):
        splitter.restoreState(state)
        return True
    return False


def get_classifier_pool(scopes) -> tuple[list[str], dict[str, list[str]]]:
    """(project roots, {scope: excluded FOV container paths}) of the shared
    classification pool -- see `ui/classifier_pool.py`. A scope with nothing
    saved yet starts from the single exclusion list kept before scopes
    existed."""
    s = _settings()
    legacy = _as_list(s.value("classifier_pool/excluded_fovs", []))
    excluded = {
        scope: _as_list(s.value(f"classifier_pool/excluded_{scope}", legacy))
        for scope in scopes
    }
    return _as_list(s.value("classifier_pool/roots", [])), excluded


def set_classifier_pool(roots: list[str], excluded: dict[str, list[str]]):
    s = _settings()
    s.setValue("classifier_pool/roots", list(roots))
    for scope, fovs in excluded.items():
        s.setValue(f"classifier_pool/excluded_{scope}", list(fovs))
    # Migrated into every scope above; an emptied scope list must not read
    # back as "nothing saved" and fall back to it.
    s.remove("classifier_pool/excluded_fovs")


def _as_list(value) -> list[str]:
    # QSettings returns a bare string for a one-element list on some
    # platforms, and None for an empty one.
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)
