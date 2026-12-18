"""Widefield PSFs for projected images and calibrated Z stacks."""

from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path

import numpy as np
import tifffile
from pyvistra.io import save_tiff


@dataclass
class PSFCalcParams:
    wavelength_um: float = 0.525
    na: float = 1.4
    ni: float = 1.515
    ns: float | None = None
    dxy_um: float | None = None  # None -> psfkit's Nyquist-limited lateral spacing
    nxy: int = 128
    dz_um: float = 0.1
    axial_range_um: float = 10.0
    axial_oversample: int = 3
    pixel_integrated: bool = False


def compute_2d_psf(params: PSFCalcParams) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Compute a 3D widefield PSF then sum-project it over z into a
    single 2D plane -- the same `_2D_SUM` step psfkit's own PSF dialog
    uses (`psf_dialog.py`'s `_compute`: `np.sum(psf, axis=0,
    keepdims=True)`), just without the rest of that dialog's model/
    aberration options.

    Returns the PSF as (1, nxy, nxy) and its (dz, dy, dx) spacing in um.

    Imports psfkit lazily -- this is the only function in the module that
    needs it (see the `psf` extra in pyproject.toml), so the rest of the
    Deconvolve page keeps working with a user-supplied PSF tiff even if
    psfkit isn't installed.
    """
    from psfkit import Optics, compute_widefield_psf, nyquist_lateral

    optics = Optics(wavelength=params.wavelength_um, na=params.na, ni=params.ni, ns=params.ns)
    dxy = params.dxy_um or nyquist_lateral(optics)
    nz = max(1, round(params.axial_range_um / params.dz_um))
    spacing = (params.dz_um, dxy, dxy)

    psf3d = compute_widefield_psf(
        optics,
        shape=(nz, params.nxy, params.nxy),
        spacing=spacing,
        pixel_integrated=params.pixel_integrated,
        axial_oversample=params.axial_oversample,
    )
    psf2d = np.sum(psf3d, axis=0, keepdims=True).astype(np.float32)
    return psf2d, spacing


def save_psf(path, psf2d: np.ndarray, spacing: tuple[float, float, float]):
    save_tiff(Path(path), psf2d, scale=spacing, input_axes="ZYX")


def compute_3d_psf(params: PSFCalcParams, spacing: tuple[float, float, float]) -> np.ndarray:
    """Calculate a centered ZYX kernel at the original stack's voxel spacing."""
    from psfkit import Optics, compute_widefield_psf

    if not all(isfinite(step) and step > 0 for step in spacing):
        raise ValueError("The source stack needs positive X, Y and Z pixel spacing.")
    nz = 2 * max(1, ceil(params.axial_range_um / (2 * spacing[0]))) + 1
    nxy = params.nxy if params.nxy % 2 else params.nxy + 1
    if nz * nxy**2 * params.axial_oversample > 16_000_000:
        raise ValueError("The PSF grid is too large. Reduce the axial range, lateral size or oversampling.")
    optics = Optics(wavelength=params.wavelength_um, na=params.na, ni=params.ni, ns=params.ns)
    psf = compute_widefield_psf(
        optics, shape=(nz, nxy, nxy), spacing=spacing, normalize="window",
        pixel_integrated=params.pixel_integrated, axial_oversample=params.axial_oversample,
    ).astype(np.float32)
    if not np.isfinite(psf).all() or psf.min() < 0 or psf.max() <= 0:
        raise ValueError("The optics and grid settings did not produce a valid PSF.")
    return psf


def psf_3d_filename(source, channel_index: int, emission_nm: float) -> str:
    stem = Path(source).stem.removesuffix(".ome")
    return f"{stem}_psf_ch{channel_index + 1:02d}_{emission_nm:g}nm_3d.ome.tif"


def save_3d_psf(destination, psf, spacing, *, params, channel_index, source):
    """Save the full kernel and its calibration, with acquisition provenance."""
    metadata = {
        "axes": "ZYX",
        "Channel": {"EmissionWavelength": params.wavelength_um * 1000, "EmissionWavelengthUnit": "nm"},
        "MapAnnotation": {
            "SourceImage": Path(source).name,
            "AcquisitionChannel": str(channel_index + 1),
            "NumericalAperture": str(params.na),
            "ImmersionRefractiveIndex": str(params.ni),
            "SampleRefractiveIndex": str(params.ns if params.ns is not None else params.ni),
        },
    }
    for axis, step in zip("ZYX", spacing):
        metadata[f"PhysicalSize{axis}"] = step
        metadata[f"PhysicalSize{axis}Unit"] = "µm"
    tifffile.imwrite(destination, psf, ome=True, photometric="minisblack", metadata=metadata)
