"""Expose a source image to the existing 2D segmentation and tile workflow."""

from dataclasses import asdict, dataclass
from pathlib import Path
import os
import tempfile

import numpy as np
from pyvistra.io import load_image
from tileclass.channel_metadata import wavelength_nm
from tileclass.tiff_source import enrich_tiff_metadata, file_identity, open_volume

from .channels import is_brightfield_name
from .combined_tiff import ChannelDescriptor, read_direct_input, write_processed_tiff


@dataclass(frozen=True)
class DirectInputParams:
    channel: int | None = None  # zero-based acquisition channel, None to infer
    z_view: str = "middle"  # middle, slice, maximum
    slice_number: int = 1  # one-based, applies only to z_view="slice"


def _view_settings(params):
    settings = asdict(params)
    if params.z_view != "slice":
        settings.pop("slice_number")
    return settings


def _direct_view(path, params, *, reference_only=False, saved_volume=False):
    if saved_volume:
        image, metadata = open_volume(path)
    else:
        image, metadata = load_image(str(path))
    try:
        if not saved_volume:
            metadata = enrich_tiff_metadata(path, metadata)
        if len(image.shape) != 5 or min(image.shape) < 1:
            raise ValueError("Expected image axes T, Z, C, Y, X.")
        _, n_z, n_channels, _, _ = image.shape
        raw_channels = metadata.get("channels") or []
        descriptors = []
        for index in range(n_channels):
            meta = raw_channels[index] if index < len(raw_channels) else {}
            name = str(meta.get("name") or f"Channel {index + 1}")
            role = "brightfield" if is_brightfield_name(name) else "fluorescence"
            descriptors.append(ChannelDescriptor(
                index, name, role, wavelength_nm(meta.get("emission_wavelength"))
            ))

        chosen = params.channel
        if chosen is None:
            chosen = next((d.source_index for d in descriptors if d.role == "brightfield"), 0)
        if not 0 <= chosen < n_channels:
            raise ValueError(f"Channel {chosen + 1} is absent. This image has {n_channels} channel(s).")

        if params.z_view == "slice":
            if not 1 <= params.slice_number <= n_z:
                raise ValueError(f"Z slice {params.slice_number} is absent. This image has {n_z} slice(s).")
            z = params.slice_number - 1
        elif params.z_view == "middle":
            z = n_z // 2
        elif params.z_view == "maximum":
            z = None
        else:
            raise ValueError(f"Unknown Z view: {params.z_view}")

        def plane(channel):
            if z is not None:
                return np.array(image[0, z, channel, :, :])
            maximum = np.array(image[0, 0, channel, :, :])
            for index in range(1, n_z):
                np.maximum(maximum, image[0, index, channel, :, :], out=maximum)
            return maximum

        if reference_only:
            return plane(chosen), tuple(descriptors), chosen, n_z
        order = (chosen, *(index for index in range(n_channels) if index != chosen))
        planes = tuple(plane(index) for index in order)
        return planes, tuple(descriptors[index] for index in order), metadata["scale"], chosen, z
    finally:
        close = getattr(image, "close", None)
        if close is not None:
            close()
        elif isinstance(image, np.memmap):
            image._mmap.close()


def preview_direct_input(path, params: DirectInputParams):
    return _direct_view(path, params, reference_only=True)


def prepare_direct_input(
    path, folder, params: DirectInputParams, *, volume_requested=False, volume_path=None,
) -> Path:
    """Cache the chosen view beside its masks, with original pixel coordinates."""
    path = Path(path)
    identity = file_identity(path)
    volume = file_identity(volume_path) if volume_path is not None else None
    recipe = _view_settings(params)
    output = Path(folder) / f"{path.stem}.tiff"
    if output.exists():
        previous = read_direct_input(output) or {}
        if (
            previous.get("source") == identity and previous.get("view") == recipe
            and previous.get("volume_requested", False) == volume_requested
            and previous.get("volume") == volume
        ):
            return output
        raise ValueError(
            "This field already has a direct view from another source or Z/channel selection. "
            "Use a separate project copy to keep the existing masks and tiles associated with their view."
        )

    planes, descriptors, scale, channel, z = _direct_view(
        volume_path or path, params, saved_volume=volume_path is not None,
    )
    if file_identity(path) != identity or (volume_path is not None and file_identity(volume_path) != volume):
        raise ValueError("The source changed while the view was being read. Retry with a stable file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # A temp file keeps an interrupted TIFF write out of the stage's file list.
    fd, temp_path = tempfile.mkstemp(dir=output.parent, prefix=".", suffix=".tmp.tiff")
    os.close(fd)
    temp_path = Path(temp_path)
    try:
        write_processed_tiff(
            temp_path, planes, scale, descriptors=descriptors,
            direct_input={
                "source": identity, "view": recipe,
                "channel_index": channel, "z_index": z, "time_index": 0,
                **({"volume_requested": True, "volume": volume} if volume_requested else {}),
            },
        )
        if output.exists():
            raise ValueError("Another run just created a direct view for this field. Retry the batch.")
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    return output
