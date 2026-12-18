"""Deconvolution driver: optional Poisson-ML deconvolution
(`core/deconvolution`) of selected fluorescence channels,
writing into 03_deconvolved/.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

from .combined_tiff import (
    BRIGHTFIELD_CHANNEL,
    TARGET_CHANNEL,
    read_processed_tiff,
    read_processing,
    read_z_count,
    write_processed_tiff,
)
from .deconvolution import deconvolve

_NM_TOKEN = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)[ _-]*nm(?![a-z])", re.IGNORECASE)


def psf_wavelength(path):
    stem = Path(path).stem
    tokens = _NM_TOKEN.findall(stem)
    if not tokens and "psf" in stem.lower():
        tokens = re.findall(r"\d+(?:\.\d+)?", stem)
    return float(tokens[0]) if len(tokens) == 1 else None


def sibling_psfs(path, wavelengths):
    """Match unique TIFF filenames to exact emission wavelengths in nm."""
    matches = {}
    for candidate in Path(path).parent.iterdir():
        if candidate.suffix.lower() not in {".tif", ".tiff"} or not candidate.is_file():
            continue
        wavelength = psf_wavelength(candidate)
        if wavelength is not None:
            try:
                with tifffile.TiffFile(candidate) as tif:
                    series = tif.series[0]
                    if "Z" in series.axes and series.shape[series.axes.index("Z")] > 1:
                        continue
            except (OSError, ValueError):
                # Older PSF naming and file validation still run when selected.
                pass
            matches.setdefault(wavelength, []).append(str(candidate))
    assigned, ambiguous = {}, []
    for channel, wavelength in wavelengths.items():
        candidates = matches.get(wavelength, [])
        if len(candidates) == 1:
            assigned[channel] = candidates[0]
        elif len(candidates) > 1:
            ambiguous.append(channel)
    return assigned, ambiguous


@dataclass
class DeconvolveParams:
    enabled: bool = False
    channels: tuple[int, ...] = (TARGET_CHANNEL,)
    # One wavelength-appropriate PSF per processed fluorescence channel.
    psf_paths: dict[int, str] = field(default_factory=dict)
    # Legacy channel-1 setting retained so old project files and callers
    # migrate without losing their configured PSF.
    psf_path: str | None = None
    zoom: float = 1.0
    # Raw counts per z-slice (the camera's dark offset). The target channel
    # is a raw z-sum, so the solver's background is this x the file's
    # slice count, plus `background` -- see `effective_background`.
    camera_offset: float = 100.0
    # Any further flat background, in summed counts.
    background: float = 0.0
    num_iter: int = 50

    def psf_for_channel(self, channel: int) -> str | None:
        return self.psf_paths.get(channel) or (
            self.psf_path if channel == TARGET_CHANNEL else None
        )


def load_psf(path) -> np.ndarray:
    """Read a PSF tiff back into a 2D array, squeezing any leading
    singleton z-axis left over from a 2D-sum-projected PSF saved by
    `core/psf_calc.py::save_psf`."""
    psf = np.asarray(tifffile.imread(path))
    while psf.ndim > 2 and psf.shape[0] == 1:
        psf = psf[0]
    return psf


def read_pixel_size_um(path) -> float | None:
    """A tiff's lateral pixel size in um, from its X resolution tag -- or
    None when it has no calibration (no tag, or tifffile's uncalibrated
    default of 1 pixel per unit)."""
    with tifffile.TiffFile(path) as tf:
        tag = tf.pages[0].tags.get("XResolution")
        if tag is None:
            return None
        numerator, denominator = tag.value
    if not numerator or numerator == denominator:
        return None
    return denominator / numerator


# How far a PSF's pixel spacing may stray from the image's (divided by
# zoom) before deconvolution refuses it. A Nyquist-sampled PSF is commonly
# 0.09 um/px against 0.065 um camera pixels -- a ~40% size error that
# deconvolves without complaint but sharpens to the wrong width.
_PSF_SPACING_TOLERANCE = 0.02


def psf_spacing_problem(
    psf_pixel_um: float | None, image_pixel_um: float | None, zoom: float = 1.0
) -> str | None:
    """Why a PSF can't be used on an image, or None if it can (or if either
    spacing is unknown, so there's nothing to check). The deconvolver
    models the PSF at the reconstruction grid's spacing, image pixel /
    zoom."""
    if psf_pixel_um is None or image_pixel_um is None:
        return None
    expected = image_pixel_um / zoom
    if abs(psf_pixel_um - expected) <= _PSF_SPACING_TOLERANCE * expected:
        return None
    zoom_note = f" / zoom {zoom:g}" if zoom != 1 else ""
    return (
        f"PSF pixel spacing is {psf_pixel_um:.4f} um but the image needs "
        f"{expected:.4f} um (pixel {image_pixel_um:.4f} um{zoom_note}). "
        "Recompute the PSF in the PSF Calculator with that lateral spacing."
    )


def effective_background(params: DeconvolveParams, n_z: int | None) -> float:
    """The solver's background for a target channel summed over `n_z` raw
    z-slices: the camera offset contributes once per slice. Raises when
    there's an offset to account for but no slice count (a file reduced
    before the count was recorded)."""
    if not params.camera_offset:
        return params.background
    if n_z is None:
        raise ValueError(
            "This file doesn't record how many z-slices were summed, so "
            "the camera offset can't be scaled to it. Re-run Data "
            "Reduction, or set the camera offset to 0."
        )
    return params.background + params.camera_offset * n_z


def run_deconvolve(
    target: np.ndarray,
    params: DeconvolveParams,
    pixel_size_um: float | None = None,
    n_z: int | None = None,
    channel: int = TARGET_CHANNEL,
) -> np.ndarray:
    """Deconvolve one fluorescence channel -- brightfield has no compatible
    PSF model here (see design.md). The input is float32 summed counts (see
    core/pipeline.py's `sum_project`), and the result stays float32 counts
    (background removed) rather than being rescaled to 16 bits: a single
    zinger can be thousands of times brighter than a dim cell, and any
    fixed min-max stretch would crush that cell to a handful of levels, or
    to 0. Contrast is set later, robustly, by percentile -- per crop at
    tile export (core/tiles.py's `to_uint8`) and in every viewer.

    `pixel_size_um` is the image's lateral pixel size; when both it and the
    PSF file's spacing are known, a mismatch raises ValueError rather than
    deconvolving with a wrongly-sized PSF. `n_z` is the number of raw
    z-slices summed into `target` (`read_z_count`), for
    `effective_background`."""
    if not params.enabled:
        return target
    # Raw summed projections are normally float32, but legacy/synthetic
    # stage files can hold uint16 fluorescence planes. Older PyTorch builds
    # cannot construct tensors from uint16 arrays, and the solver models
    # continuous counts in any case.
    target = np.asarray(target, dtype=np.float32)
    psf_path = params.psf_for_channel(channel)
    if not psf_path:
        raise ValueError(f"a PSF is required for fluorescence channel {channel}")
    problem = psf_spacing_problem(
        read_pixel_size_um(psf_path), pixel_size_um, params.zoom
    )
    if problem:
        raise ValueError(problem)
    background = effective_background(params, n_z)
    psf = load_psf(psf_path)
    result = deconvolve(
        target,
        psf,
        zoom=params.zoom,
        background=background,
        num_iter=params.num_iter,
    )
    restored = result.restored.detach().cpu().numpy()
    return np.maximum(restored, 0).astype(np.float32, copy=False)


@dataclass
class DeconvolveProcessResult:
    path: Path
    success: bool
    output_path: Path | None = None
    error: str | None = None


def deconvolve_and_save(
    path: Path, outdir: Path, params: DeconvolveParams = DeconvolveParams()
) -> DeconvolveProcessResult:
    """Deconvolve selected fluorescence planes and write the full channel
    stack, with brightfield and unselected planes passed through unchanged,
    into `outdir` (03_deconvolved/). `path` is typically a file already in
    02_denoised/ if that stage ran, else 01_reduced/ -- see
    core.project.resolve_2d_source. Catches any exception so a batch run
    doesn't abort on the first bad file."""
    path = Path(path)
    outdir = Path(outdir)
    try:
        outdir.mkdir(parents=True, exist_ok=True)

        source_channels, scale, descriptors = read_processed_tiff(path)
        n_z = read_z_count(path)
        output_path = outdir / f"{path.stem}.tiff"
        if params.enabled and output_path.exists():
            existing_channels, _existing_scale, existing_descriptors = read_processed_tiff(
                output_path
            )
            if len(existing_channels) != len(source_channels) or existing_descriptors != descriptors:
                raise ValueError(
                    "existing deconvolved output has a different channel layout; move it aside "
                    "or rerun into a clean project before changing Data Reduction channels"
                )
        else:
            existing_channels = source_channels

        invalid = [
            channel
            for channel in params.channels
            if channel == BRIGHTFIELD_CHANNEL or not 0 <= channel < len(source_channels)
        ]
        if invalid:
            raise ValueError(f"invalid fluorescence channels selected for deconvolution: {invalid}")

        selected = set(params.channels) if params.enabled else set()
        pixel_size_um = read_pixel_size_um(path)
        output_channels = tuple(
            run_deconvolve(source, params, pixel_size_um, n_z, channel=index)
            if index in selected
            else existing_channels[index]
            for index, source in enumerate(source_channels)
        )

        history = read_processing(output_path if params.enabled and output_path.exists() else path)
        if selected:
            history.append({
                "step": "deconvolve", "psf_by_processed_plane_zero_based": {
                    index: Path(params.psf_for_channel(index)).name for index in sorted(selected)
                },
                "zoom": params.zoom, "iterations": params.num_iter,
                "camera_offset": params.camera_offset, "background": params.background,
            })
        write_processed_tiff(
            output_path,
            output_channels,
            scale,
            n_z=n_z,
            descriptors=descriptors,
            processing=history,
        )

        return DeconvolveProcessResult(path=path, success=True, output_path=output_path)
    except Exception as exc:
        return DeconvolveProcessResult(path=path, success=False, error=str(exc))
