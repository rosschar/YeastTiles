"""Shared I/O for the processed-channel 2D TIFF held by every image stage.

Channel 0 is the flattened brightfield plane and channel 1 is the selected
target projection, preserving the original two-channel contract. Additional
fluorescence projections follow. Embedded channel metadata records the source
acquisition index, display name, wavelength, and role so later stages can
address every channel without guessing.

Pulled out of core/pipeline.py (which produces these files) since
core/denoise.py, core/deconvolve.py and core/tiles.py all need to read them
back too, and none of those are really "about" the flatten stage.
"""

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tifffile

from tileclass.channel_metadata import channel_labels

# Channel order within the combined 2D output tiff -- the one place this
# convention is defined. Segmentation (core/segmentation.py) only ever
# reads BRIGHTFIELD_CHANNEL; denoise/deconvolve can read every plane, while
# legacy tile/model paths still treat channels 0 and 1 as brightfield/target.
BRIGHTFIELD_CHANNEL = 0
TARGET_CHANNEL = 1

# Stored as JSON because ImageJ metadata supports scalar strings reliably but
# not a nested list of dictionaries. Files written before multichannel support
# have no key and are interpreted as the legacy brightfield/target pair.
CHANNELS_KEY = "yeastprep_channels"
DIRECT_INPUT_KEY = "yeastprep_direct_input"
PROCESSING_KEY = "yeastprep_processing"


@dataclass(frozen=True)
class ChannelDescriptor:
    """Meaning of one plane in a processed TIFF's C axis."""

    source_index: int | None
    name: str
    role: str = "fluorescence"  # brightfield, target, or fluorescence
    emission_nm: float | None = None


def default_channel_descriptors(n_channels: int) -> tuple[ChannelDescriptor, ...]:
    """Best-effort descriptors for legacy files without embedded metadata."""
    descriptors = []
    for index in range(n_channels):
        if index == BRIGHTFIELD_CHANNEL:
            descriptors.append(ChannelDescriptor(None, "Brightfield", "brightfield"))
        elif index == TARGET_CHANNEL:
            descriptors.append(ChannelDescriptor(None, "Target/fluorescence", "target"))
        else:
            descriptors.append(ChannelDescriptor(None, f"Fluorescence {index}", "fluorescence"))
    return tuple(descriptors)


def descriptor_labels(descriptors, *, fluorescence_only=False):
    return channel_labels({
        index: asdict(descriptor)
        for index, descriptor in enumerate(descriptors)
        if not fluorescence_only or descriptor.role != "brightfield"
    })


def combine_channels(brightfield: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Stack a flattened brightfield slice and a target-channel image into
    one (2, Ny, Nx) array -- BRIGHTFIELD_CHANNEL first, TARGET_CHANNEL
    second. One file per FOV instead of two parallel folders matched by
    filename stem: fewer places for the two halves of a FOV to drift out
    of sync. Manual correction in the real Cellpose GUI reads/writes a
    brightfield-only companion file instead (`write_brightfield_tiff`) --
    cellpose 4's SAM model dropped channel selection, so nothing short of
    a real single-channel file keeps it from segmenting on the target
    channel too.

    A tiff holds one dtype, so a float32 target (01_reduced/'s raw summed
    counts -- see core/pipeline.py's `sum_project`) makes the whole file
    float32. Brightfield is always uint16 and survives that exactly; the
    readers below hand it back as uint16 (`_brightfield_as_uint16`)."""
    return np.stack([brightfield, target], axis=0)


def combine_processed_channels(channels) -> np.ndarray:
    """Stack any number of equally-sized processed 2D planes."""
    arrays = [np.asarray(channel) for channel in channels]
    if not arrays:
        raise ValueError("a stage TIFF requires at least one image channel")
    if any(array.ndim != 2 for array in arrays):
        raise ValueError("every processed channel must be a 2D image")
    if any(array.shape != arrays[0].shape for array in arrays[1:]):
        raise ValueError("all processed channels must have the same shape")
    return np.stack(arrays, axis=0)


def _brightfield_as_uint16(brightfield: np.ndarray) -> np.ndarray:
    """Undo `combine_channels`' float32 upcast of the brightfield channel
    in a file whose target channel is float -- brightfield is integer
    counts at every stage, so this is lossless, and segmentation plus the
    Cellpose-GUI companion tiff keep seeing the same 16-bit image."""
    if brightfield.dtype.kind == "f":
        return np.clip(np.round(brightfield), 0, 65535).astype(np.uint16)
    return brightfield


def load_brightfield_channel(path) -> np.ndarray:
    """Read just the brightfield channel back out of a combined-channel
    tiff -- the common case: segmentation and every current display panel
    only ever need this one channel, never the target/DAPI one."""
    with tifffile.TiffFile(path) as tif:
        if DIRECT_INPUT_KEY in (tif.imagej_metadata or {}):
            return tif.pages[0].asarray()
        image = tif.asarray()
    return _brightfield_as_uint16(image if image.ndim == 2 else image[BRIGHTFIELD_CHANNEL])


def _descriptors_from_metadata(metadata, n_channels: int) -> tuple[ChannelDescriptor, ...]:
    raw = (metadata or {}).get(CHANNELS_KEY)
    if not raw:
        return default_channel_descriptors(n_channels)
    try:
        values = json.loads(raw)
        descriptors = tuple(
            ChannelDescriptor(
                source_index=(
                    None if value.get("source_index") is None else int(value["source_index"])
                ),
                name=str(value.get("name") or f"Channel {index}"),
                role=str(value.get("role") or "fluorescence"),
                emission_nm=(
                    None if value.get("emission_nm") is None else float(value["emission_nm"])
                ),
            )
            for index, value in enumerate(values)
        )
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        return default_channel_descriptors(n_channels)
    return descriptors if len(descriptors) == n_channels else default_channel_descriptors(n_channels)


def read_channel_descriptors(path) -> tuple[ChannelDescriptor, ...]:
    """Read channel identities without loading image pixels."""
    with tifffile.TiffFile(path) as tf:
        shape = tf.series[0].shape
        n_channels = int(shape[-3]) if len(shape) >= 3 else 1
        return _descriptors_from_metadata(tf.imagej_metadata, n_channels)


def read_channel_count(path) -> int:
    """Return the number of processed planes without loading image pixels."""
    with tifffile.TiffFile(path) as tf:
        shape = tf.series[0].shape
    return int(shape[-3]) if len(shape) >= 3 else 1


# Brightfield-only companion tiffs (see `write_brightfield_tiff`) live in
# this subdirectory of a stage folder, not flat alongside the combined
# tiffs -- every stage-folder file listing in the app (the tree panel's
# `stage_file_status`, denoise training's file pooling, stage-completion
# checks) does a non-recursive `*.tiff` glob over the stage folder itself,
# so a companion sitting flat there would show up as a bogus extra FOV.
# A subdirectory keeps it invisible to all of those without needing each
# one individually taught to filter it out.
CELLPOSE_GUI_SUBDIR = ".cellpose_bf"


def brightfield_tiff_path(path) -> Path:
    """Where the single-channel brightfield-only companion tiff for `path`
    lives -- the one place this convention is defined. See
    `write_brightfield_tiff` for why it exists."""
    path = Path(path)
    return path.parent / CELLPOSE_GUI_SUBDIR / path.name


def write_brightfield_tiff(path) -> Path:
    """Write (if missing or stale) the single-channel brightfield-only tiff
    the real Cellpose GUI operates on. Cellpose 4's SAM model removed
    channel selection (no more chan/chan2), so anything that opens the
    multichannel processed TIFF directly -- interactive correction, or
    File > Train -- ends up segmenting/training on fluorescence too.
    Written straight from the existing brightfield channel, no bit-depth
    change."""
    path = Path(path)
    bf_path = brightfield_tiff_path(path)
    if not bf_path.exists() or bf_path.stat().st_mtime < path.stat().st_mtime:
        bf_path.parent.mkdir(parents=True, exist_ok=True)
        # Written to a temp file then renamed into place: a batch run and
        # the Cellpose-GUI button can both refresh the same copy, and
        # Cellpose may be reading it -- none of them should see half a file.
        fd, tmp = tempfile.mkstemp(dir=bf_path.parent, prefix=".", suffix=".tmp.tiff")
        os.close(fd)
        try:
            tifffile.imwrite(tmp, load_brightfield_channel(path))
            os.replace(tmp, bf_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    return bf_path


def load_combined_channels(path) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility reader for the standard brightfield/target pair."""
    arr = tifffile.imread(path)
    return _brightfield_as_uint16(arr[BRIGHTFIELD_CHANNEL]), arr[TARGET_CHANNEL]


def load_processed_channels(path) -> tuple[np.ndarray, ...]:
    """Read every processed plane, restoring brightfield to uint16."""
    return read_processed_tiff(path)[0]


# ImageJ-metadata key for how many raw z-slices were summed into fluorescence
# channels. Each fluorescence plane is a raw sum, so
# its camera-offset pedestal is offset x this count -- what deconvolution
# needs as its background (core/deconvolve.py's `effective_background`).
Z_COUNT_KEY = "nz"


def write_combined_tiff(
    path, brightfield: np.ndarray, target: np.ndarray, scale, n_z: int | None = None
) -> None:
    """Write a legacy brightfield/target pair through the generic writer.

    Uses the same ImageJ layout pyvistra's `save_tiff` writes (which has no
    way to pass `n_z` along), plus
    `Z_COUNT_KEY` when `n_z` is known. Every 2D stage writes through this
    and carries the count forward from its source (`read_z_count`)."""
    write_processed_tiff(
        path,
        (brightfield, target),
        scale,
        n_z=n_z,
        descriptors=default_channel_descriptors(2),
    )


def write_processed_tiff(
    path,
    channels,
    scale,
    *,
    n_z: int | None = None,
    descriptors: tuple[ChannelDescriptor, ...] | list[ChannelDescriptor] | None = None,
    direct_input: dict | None = None,
    processing: list[dict] | None = None,
) -> None:
    """Write an arbitrary processed-channel stack with identity metadata."""
    dz, dy, dx = scale
    combined = combine_processed_channels(channels)
    descriptors = tuple(descriptors or default_channel_descriptors(len(combined)))
    if len(descriptors) != len(combined):
        raise ValueError("channel descriptor count does not match image channel count")
    metadata = {"axes": "TZCYX", "spacing": dz, "unit": "um"}
    if n_z is not None:
        metadata[Z_COUNT_KEY] = int(n_z)
    metadata[CHANNELS_KEY] = json.dumps([asdict(descriptor) for descriptor in descriptors])
    if direct_input is not None:
        metadata[DIRECT_INPUT_KEY] = json.dumps(direct_input)
    if processing:
        metadata[PROCESSING_KEY] = json.dumps(processing)
    tifffile.imwrite(
        path,
        combined[np.newaxis, np.newaxis],
        imagej=True,
        resolution=(1.0 / dx if dx > 0 else 1.0, 1.0 / dy if dy > 0 else 1.0),
        metadata=metadata,
    )


def read_z_count(path) -> int | None:
    """How many raw z-slices `path`'s target channel sums, or None for a
    file written before that was recorded."""
    with tifffile.TiffFile(path) as tf:
        value = (tf.imagej_metadata or {}).get(Z_COUNT_KEY)
    return int(value) if value is not None else None


def read_combined_tiff(path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Read a combined-channel tiff back into brightfield/target arrays
    plus its pixel scale. Plain tifffile, not pyvistra's generic
    `load_image`, which is built for raw acquisition stacks and mis-infers
    axis order for these already-2D, non-acquisition tiffs."""
    with tifffile.TiffFile(path) as tf:
        arr = tf.asarray()
        page = tf.pages[0]
        dz = (tf.imagej_metadata or {}).get("spacing", 1.0)
        xres = page.tags["XResolution"].value
        yres = page.tags["YResolution"].value
        dx = xres[1] / xres[0] if xres[0] else 1.0
        dy = yres[1] / yres[0] if yres[0] else 1.0
    return _brightfield_as_uint16(arr[BRIGHTFIELD_CHANNEL]), arr[TARGET_CHANNEL], (dz, dy, dx)


def read_processed_tiff(
    path,
) -> tuple[tuple[np.ndarray, ...], tuple[float, float, float], tuple[ChannelDescriptor, ...]]:
    """Read every plane, pixel scale, and channel descriptor from a stage TIFF."""
    with tifffile.TiffFile(path) as tf:
        arr = np.asarray(tf.asarray())
        page = tf.pages[0]
        metadata = tf.imagej_metadata or {}
        dz = metadata.get("spacing", 1.0)
        xres = page.tags["XResolution"].value
        yres = page.tags["YResolution"].value
        dx = xres[1] / xres[0] if xres[0] else 1.0
        dy = yres[1] / yres[0] if yres[0] else 1.0
    if arr.ndim == 2:
        arr = arr[np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"expected a YX or CYX stage TIFF, got {arr.shape}")
    first = arr[0] if DIRECT_INPUT_KEY in metadata else _brightfield_as_uint16(arr[0])
    channels = (first, *arr[1:])
    return channels, (dz, dy, dx), _descriptors_from_metadata(metadata, arr.shape[0])


def read_direct_input(path) -> dict | None:
    with tifffile.TiffFile(path) as tif:
        raw = (tif.imagej_metadata or {}).get(DIRECT_INPUT_KEY)
    return json.loads(raw) if raw is not None else None


def read_processing(path) -> list[dict]:
    with tifffile.TiffFile(path) as tif:
        raw = (tif.imagej_metadata or {}).get(PROCESSING_KEY, "[]")
    return json.loads(raw)
