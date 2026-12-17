"""Reusable field-flattening driver.

Generalizes notebooks/01_flatten_field.ipynb's notebook-only `process_file`
into functions callable from the yeastprep UI (which needs the
intermediate diagnostics, not just the final files) and from the batch CLI
(`core/cli.py`, which only needs `process_and_save`).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile
from pyvistra.io import load_image

from .channels import ChannelSelection
from .combined_tiff import ChannelDescriptor, write_processed_tiff
from .focus import (
    TileVarianceStack,
    compute_tile_variance_stack,
    fit_focal_indices_to_poly2d,
    peaks_from_variance_stack,
    resample_focal_slice,
)

DEFAULT_CHANNELS = ChannelSelection(brightfield=0, projection=1)
MAX_CROP_BORDER_PERCENT = 49


@dataclass
class FlattenFieldParams:
    num_tiles_y: int = 8
    num_tiles_x: int = 8
    inverted_variance_prominence: float = 100
    poly_degree: tuple[int, int] = (2, 2)
    offset_um: float = 1.0
    crop_border_percent: int = 0  # minimum per edge; 0 retains the full field


@dataclass
class LoadedVolume:
    path: Path
    img3d: np.ndarray  # brightfield channel, (Nz, Ny, Nx)
    projection3d: np.ndarray  # target/DAPI channel, (Nz, Ny, Nx)
    scale: tuple[float, float, float]  # (dz, dy, dx) in um
    channels_meta: list[dict] = field(default_factory=list)
    # Output order is always brightfield, selected target, then every other
    # fluorescence channel. Keeping that order stable preserves the original
    # channel-0/channel-1 contract while retaining the rest of the acquisition.
    processed_volumes: tuple[np.ndarray, ...] = field(default_factory=tuple)
    processed_descriptors: tuple[ChannelDescriptor, ...] = field(default_factory=tuple)


def _emission_nm(meta: dict) -> float | None:
    value = meta.get("emission_wavelength")
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def load_volume(path: Path, channels: ChannelSelection = DEFAULT_CHANNELS) -> LoadedVolume:
    """Load all raw channels and order them for the processed TIFF.

    Brightfield and the selected target remain first. Every other raw
    fluorescence channel follows in acquisition order.
    """
    path = Path(path)
    img, meta = load_image(str(path))
    n_channels = int(img.shape[2])
    if not 0 <= channels.brightfield < n_channels:
        raise ValueError(f"brightfield channel {channels.brightfield + 1} is out of range")
    if not 0 <= channels.projection < n_channels:
        raise ValueError(f"target channel {channels.projection + 1} is out of range")
    if channels.brightfield == channels.projection:
        raise ValueError("brightfield and target must be different channels")

    channels_meta = list(meta.get("channels") or [])
    output_source_indices = [channels.brightfield, channels.projection]
    output_source_indices.extend(
        index for index in range(n_channels) if index not in output_source_indices
    )
    processed_volumes = tuple(
        np.asarray(img[0, :, source_index, :, :]) for source_index in output_source_indices
    )

    descriptors = []
    for output_index, source_index in enumerate(output_source_indices):
        channel_meta = channels_meta[source_index] if source_index < len(channels_meta) else {}
        descriptors.append(
            ChannelDescriptor(
                source_index=source_index,
                name=str(channel_meta.get("name") or f"Acquisition channel {source_index + 1}"),
                role=(
                    "brightfield"
                    if output_index == 0
                    else "target" if output_index == 1 else "fluorescence"
                ),
                emission_nm=_emission_nm(channel_meta),
            )
        )
    img3d = processed_volumes[0]
    projection3d = processed_volumes[1]
    dz, dy, dx = meta["scale"]
    return LoadedVolume(
        path=path,
        img3d=img3d,
        projection3d=projection3d,
        scale=(dz, dy, dx),
        channels_meta=channels_meta,
        processed_volumes=processed_volumes,
        processed_descriptors=tuple(descriptors),
    )


@dataclass
class FocusDiagnostics:
    variance_stack: TileVarianceStack
    coarse_focal_indices: np.ndarray  # (num_tiles_y, num_tiles_x)
    fine_focus_indices: np.ndarray  # (Ny, Nx)


def compute_focus_diagnostics(
    volume: LoadedVolume, params: FlattenFieldParams
) -> FocusDiagnostics:
    """Stages A-C: variance stack -> per-tile peaks -> fitted surface."""
    _Nz, Ny, Nx = volume.img3d.shape
    variance_stack = compute_tile_variance_stack(
        volume.img3d, params.num_tiles_y, params.num_tiles_x
    )
    coarse_focal_indices = peaks_from_variance_stack(
        variance_stack, params.inverted_variance_prominence
    )
    fine_focus_indices = fit_focal_indices_to_poly2d(
        coarse_focal_indices,
        Nx,
        Ny,
        variance_stack.tile_info,
        poly_degree=params.poly_degree,
    )
    return FocusDiagnostics(
        variance_stack=variance_stack,
        coarse_focal_indices=coarse_focal_indices,
        fine_focus_indices=fine_focus_indices,
    )


def _field_crop_slices(shape: tuple[int, int], border_percent: int) -> tuple[slice, slice]:
    """Keep the largest centered square after trimming at least the given border."""
    if not 0 <= border_percent <= MAX_CROP_BORDER_PERCENT:
        raise ValueError(f"Crop border must be between 0 and {MAX_CROP_BORDER_PERCENT}%.")
    if border_percent == 0:
        return slice(None), slice(None)

    height, width = shape
    # Round each minimum margin up so even an odd-sized field loses at least
    # the requested percentage at every edge.
    margin_y = (height * border_percent + 99) // 100
    margin_x = (width * border_percent + 99) // 100
    side = min(height - 2 * margin_y, width - 2 * margin_x)
    if side < 2:
        raise ValueError("Crop border leaves fewer than two pixels per side. Lower the percentage.")
    top = (height - side) // 2
    left = (width - side) // 2
    return slice(top, top + side), slice(left, left + side)


def compute_focal_slice(
    volume: LoadedVolume, diagnostics: FocusDiagnostics, params: FlattenFieldParams
) -> np.ndarray:
    """Stage D: resample the full flattened field, then apply the optional crop."""
    dz_um = volume.scale[0]
    full_slice = resample_focal_slice(
        volume.img3d,
        diagnostics.fine_focus_indices,
        dz_um=dz_um,
        offset_um=params.offset_um,
    )
    return full_slice[_field_crop_slices(full_slice.shape, params.crop_border_percent)]


def sum_project(volume: LoadedVolume) -> np.ndarray:
    """Sum the target channel over z, kept as float32 raw summed counts --
    no offset subtraction, no rescale. A full-stack sum easily exceeds
    65535 (a plain uint16 `astype` wrapped bright nuclei around to dim
    ones), and squeezing it into uint16 here would cost deconvolution
    twice: its Poisson model wants counts, not an arbitrary per-FOV
    stretch, and sharpened peaks above an input already pinned at 65535
    had nowhere to go but the clip. The camera offset is left in too: it's
    a flat camera_offset x Nz pedestal, which deconvolution models as its
    background (core/deconvolve.py's `effective_background`) rather than
    having it clipped away slice by slice, which biased the noise. It
    stays float32 counts through deconvolution too: no stage ever min-max
    rescales it (one zinger would crush every dim cell), and contrast is
    set by percentile at tile export. A 2D float32 plane is still a
    fraction of the raw stack's size."""
    return sum_project_stack(volume.projection3d)


def sum_project_stack(stack: np.ndarray) -> np.ndarray:
    """Sum one fluorescence Z stack without uint16 overflow."""
    summed = np.zeros(stack.shape[1:], dtype=np.float64)
    for plane in stack:  # one slice at a time: no float copy of the stack
        summed += plane
    return summed.astype(np.float32)


@dataclass
class ProcessResult:
    path: Path
    success: bool
    output_path: Path | None = None
    error: str | None = None


def process_and_save(
    path: Path,
    outdir: Path,
    params: FlattenFieldParams = FlattenFieldParams(),
    channels: ChannelSelection = DEFAULT_CHANNELS,
) -> ProcessResult:
    """Full pipeline for one file: load, flatten, sum-project, save both
    channels combined into a single tiff. Catches any exception so a
    batch run over many files doesn't abort on the first bad one (unlike
    the original notebook loop)."""
    path = Path(path)
    outdir = Path(outdir)
    try:
        outdir.mkdir(parents=True, exist_ok=True)

        volume = load_volume(path, channels)
        diagnostics = compute_focus_diagnostics(volume, params)
        focal_slice = compute_focal_slice(volume, diagnostics, params)
        # `focal_slice` is already cropped by compute_focal_slice. Project
        # every fluorescence channel from the uncropped raw geometry using
        # the same centered crop.
        raw_shape = volume.projection3d.shape[1:]
        crop_slices = _field_crop_slices(raw_shape, params.crop_border_percent)
        projected_channels = [
            sum_project_stack(stack)[crop_slices] for stack in volume.processed_volumes[1:]
        ]
        processed_channels = [focal_slice, *projected_channels]

        output_path = outdir / f"{path.stem}.tiff"
        if output_path.exists():
            with tifffile.TiffFile(output_path) as previous:
                previous_shape = previous.series[0].shape[-2:]
            if previous_shape != focal_slice.shape:
                raise ValueError(
                    f"Existing reduced image is {previous_shape}, but the new output is "
                    f"{focal_slice.shape}. Use a separate project/output folder to change "
                    "the field size without invalidating existing masks and annotations."
                )
        write_processed_tiff(
            output_path,
            processed_channels,
            volume.scale,
            n_z=volume.projection3d.shape[0],
            descriptors=volume.processed_descriptors,
        )

        return ProcessResult(path=path, success=True, output_path=output_path)
    except Exception as exc:
        return ProcessResult(path=path, success=False, error=str(exc))


