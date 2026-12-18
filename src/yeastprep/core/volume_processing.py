"""Optional Z-stack processing before deriving the 2D segmentation view."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from pyvistra.io import load_image

from tileclass.source_stack import SourceStack
from tileclass.stack_export import _acquisition_sidecars, _json_value, _source_metadata
from tileclass.tiff_source import enrich_tiff_metadata, file_identity, read_volume_header, tiff_metadata, VOLUME_HEADER
from tileclass.channel_metadata import wavelength_nm
from .channels import is_brightfield_name
from .deconvolution import deconvolve
from .denoise import denoise_image

@dataclass(frozen=True)
class VolumeParams:
    denoise_channels: tuple[int, ...] = ()
    psf_paths: tuple[tuple[int, str], ...] = ()
    signatures: tuple[tuple[int, str, float | None], ...] = ()
    steps: int = 2000
    camera_offset: float = 100.0
    background: float = 0.0
    num_iter: int = 50


def _psf_for_volume(path, source_scale):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        psf = np.asarray(series.asarray(), dtype=np.float32)
        if psf.ndim != 3 or psf.shape[0] < 2 or not series.axes.endswith("YX") or series.axes[0] in "CT":
            raise ValueError(f"{Path(path).name} needs a volumetric ZYX PSF.")
    spacing, _ = tiff_metadata(path)
    for axis, observed, expected in zip("ZYX", spacing, source_scale):
        if not expected or not observed:
            raise ValueError(f"Missing {axis} calibration. Both the source stack and PSF need calibrated Z, Y, and X spacing.")
        if not np.isclose(observed, expected, rtol=0.02, atol=0.0):
            raise ValueError(f"PSF {axis} spacing is {observed:g} µm. The stack needs {expected:g} µm.")
    if not np.isfinite(psf).all() or (psf < 0).any() or psf.sum(dtype=np.float64) <= 0:
        raise ValueError("The 3D PSF must have finite nonnegative intensities and positive total intensity.")
    return psf


def _process_volume(image, output, params, psfs, cancelled):
    nz, nc, _, _ = output.shape
    for channel in range(nc):
        for z in range(nz):
            if cancelled():
                raise InterruptedError("Volume processing cancelled.")
            plane = np.asarray(image[0, z, channel, :, :])
            if channel in params.denoise_channels:
                plane = np.maximum(denoise_image(plane, steps=params.steps), 0)
            output[z, channel] = plane
        if channel in psfs:
            if cancelled():
                raise InterruptedError("Volume processing cancelled.")
            restored = deconvolve(
                np.ascontiguousarray(output[:, channel], dtype=np.float32), psfs[channel],
                background=params.camera_offset + params.background, num_iter=params.num_iter,
            ).restored.detach().cpu().numpy()
            output[:, channel] = np.maximum(restored, 0)


def prepare_volume(path, folder, params: VolumeParams, *, cancelled=lambda: False) -> Path | None:
    """Save the complete processed stack. Return None when using the source stack as-is."""
    if not params.denoise_channels and not params.psf_paths:
        return None
    path = Path(path)
    source = file_identity(path)
    psfs = dict(params.psf_paths)
    recipe = {
        "denoise_channels_zero_based": list(params.denoise_channels),
        "denoise_steps": params.steps if params.denoise_channels else None,
        "deconvolution_psfs_by_channel": {
            str(channel): file_identity(psf_path) for channel, psf_path in psfs.items()
        },
        "iterations": params.num_iter if psfs else None,
        "camera_offset": params.camera_offset if psfs else None,
        "background": params.background if psfs else None,
    }
    output = Path(folder) / f"{path.stem}.tiff"
    if output.exists():
        previous = read_volume_header(output)
        if previous.get("source") == source and previous.get("processing") == recipe:
            return output
        raise ValueError("A different processed volume already exists for this field. Use a separate project copy.")

    image, metadata = load_image(str(path))
    try:
        metadata = enrich_tiff_metadata(path, metadata)
        nz, nc, height, width = image.shape[1:]
        invalid = (set(params.denoise_channels) | psfs.keys()) - set(range(nc))
        if invalid:
            labels = ", ".join(str(index + 1) for index in sorted(invalid))
            raise ValueError(f"Acquisition channel(s) {labels} are absent in this stack.")
        if psfs and nz < 2:
            raise ValueError("3D deconvolution requires more than one Z slice.")
        source_channels = metadata.get("channels") or ()
        selected = set(params.denoise_channels) | psfs.keys()
        for channel, role, emission in params.signatures:
            if channel not in selected or channel >= len(source_channels):
                continue
            info = source_channels[channel]
            source_role = "brightfield" if is_brightfield_name(info.get("name") or "") else "fluorescence"
            wavelength = wavelength_nm(info.get("emission_wavelength"))
            if role != source_role or (wavelength is not None and emission is not None and wavelength != emission):
                raise ValueError(f"Acquisition channel {channel + 1} differs from the previewed field.")
        for channel in psfs:
            name = source_channels[channel].get("name") if channel < len(source_channels) else ""
            if is_brightfield_name(name or ""):
                raise ValueError(f"Channel {channel + 1} is brightfield. A fluorescence PSF cannot be used for it.")
        scale = metadata.get("calibrated_scale", metadata["scale"])
        kernels = {channel: _psf_for_volume(psf, scale) for channel, psf in psfs.items()}
        stack = SourceStack(image, path, (height, width), metadata=metadata)
        header = _json_value({
            "source": source, "processing": recipe, "metadata": metadata,
            "acquisition": _source_metadata(stack), "sidecars": _acquisition_sidecars(path),
        })
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".volume_") as temporary:
            pending = Path(temporary) / output.name
            staged = tifffile.memmap(
                pending, shape=(nz, nc, height, width), dtype=np.result_type(image.dtype, np.float32),
                bigtiff=True, photometric="minisblack", metadata={"axes": "ZCYX", VOLUME_HEADER: header},
            )
            try:
                _process_volume(image, staged, params, kernels, cancelled)
                staged.flush()
            finally:
                staged._mmap.close()
            if cancelled():
                raise InterruptedError("Volume processing cancelled.")
            if file_identity(path) != source or any(
                file_identity(psf) != recipe["deconvolution_psfs_by_channel"][str(channel)]
                for channel, psf in psfs.items()
            ):
                raise ValueError("An input file changed during processing. Retry with stable files.")
            if output.exists():
                raise ValueError("Another run just saved a volume for this field. Retry the batch.")
            pending.replace(output)
    finally:
        close = getattr(image, "close", None)
        if close is not None:
            close()
    return output
