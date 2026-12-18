"""Read original microscopy planes aligned with a YeastPrep cell crop."""

from pathlib import Path

import numpy as np

RAW_EXTENSIONS = {".ims", ".czi", ".nd2"}
MARKER_COLORS = ("#35ee67", "#ff00ea")


def axis_slices(center: float, size: int, limit: int) -> tuple[slice, slice]:
    """Source and padded destination slices for one axis of a cell crop."""
    start = int(round(center)) - size // 2
    src_start, src_end = max(start, 0), min(start + size, limit)
    return slice(src_start, src_end), slice(src_start - start, src_end - start)


class SourceStack:
    """The raw stack and the full or centered-square field used for segmentation."""

    def __init__(self, proxy, path, field_shape, channel_names=(), *, metadata=None):
        if len(proxy.shape) != 5 or min(proxy.shape) < 1:
            raise ValueError("The original stack must have time, Z, channel, row and column axes.")
        raw_shape = proxy.shape[-2:]
        if (
            len(field_shape) != 2
            or any(n < 1 or n > raw for n, raw in zip(field_shape, raw_shape))
            or (tuple(field_shape) != tuple(raw_shape) and field_shape[0] != field_shape[1])
        ):
            raise ValueError("The field dimensions do not match a full or centered-square raw image.")
        self.proxy = proxy
        self.path = Path(path)
        self.field_shape = tuple(field_shape)
        self.origin = tuple((raw - n) // 2 for n, raw in zip(field_shape, raw_shape))
        self.channel_names = tuple(channel_names)
        self.metadata = {} if metadata is None else metadata
        self.n_z, self.n_channels = proxy.shape[1:3]

    def close(self):
        close = getattr(self.proxy, "close", None)
        if close is not None:
            close()

    def raw_crop_region(self, centroid, shape):
        """Map a tile window to original XY, clipping at actual image edges."""
        starts = (
            int(round(center)) - size // 2 + offset
            for center, size, offset in zip(centroid, shape, self.origin)
        )
        return tuple(
            slice(max(0, start), min(limit, start + size))
            for start, size, limit in zip(starts, shape, self.proxy.shape[-2:])
        )

    def _plane(self, z, channel, src):
        slices = tuple(
            slice(offset + part.start, offset + part.stop)
            for offset, part in zip(self.origin, src)
        )
        return np.asarray(self.proxy[0, z, channel, *slices])

    def projection(self, channel):
        """Sum one raw channel over Z in the segmentation field's XY frame."""
        field = tuple(slice(0, size) for size in self.field_shape)
        summed = np.zeros(self.field_shape, dtype=np.float64)
        for z in range(self.n_z):
            summed += self._plane(z, channel, field)
        return summed.astype(np.float32)

    def cell_plane(self, z, centroid, size):
        """Return all raw channels in one Z-slice with the same padding as the tile."""
        src, dst = zip(*(
            axis_slices(center, size, limit)
            for center, limit in zip(centroid, self.field_shape)
        ))
        cropped = np.zeros((self.n_channels, size, size), dtype=self.proxy.dtype)
        for channel in range(self.n_channels):
            cropped[channel, *dst] = self._plane(z, channel, src)
        return cropped


def open_source_stack(root, stem, field_shape, *, filename=None):
    """Resolve the same-stem acquisition using paths relative to the project drive."""
    matches = [
        path for path in Path(root).iterdir()
        if path.is_file() and path.stem == stem
        and (path.suffix.lower() in RAW_EXTENSIONS or (
            filename is not None and path.suffix.lower() in {".tif", ".tiff"}
        ))
        and (filename is None or path.name == filename)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching source image for {stem} in {root}.")
    try:
        from pyvistra.io import load_image
    except ImportError as exc:
        raise RuntimeError("Viewing original stacks requires the YeastPrep image reader.") from exc
    path = matches[0]
    proxy, metadata = load_image(str(path))
    names = [channel.get("name") for channel in (metadata.get("channels") or [])]
    try:
        return SourceStack(proxy, path, field_shape, names, metadata=metadata)
    except ValueError:
        proxy.close()
        raise


def cell_source_stack(container):
    """Find the raw source and field shape for a packed tile container."""
    path = container.path
    if path.parent.name != "05_tiles":
        raise ValueError("Open the tiles in their YeastPrep project's 05_tiles folder.")
    root = path.parent.parent
    field_shape = container.metadata.get("field_shape")
    if field_shape is None:
        # Legacy exports contain the centroid but not the field dimensions.
        from tifffile import TiffFile

        reduced = root / "01_reduced" / f"{path.stem}.tiff"
        if not reduced.is_file():
            raise ValueError("The original field dimensions are missing. Re-export the tiles first.")
        with TiffFile(reduced) as tif:
            field_shape = tif.series[0].shape[-2:]
    stack = open_source_stack(
        root, path.stem, field_shape, filename=container.metadata.get("raw_filename")
    )
    expected = container.metadata.get("raw_shape")
    if expected is not None and tuple(expected) != tuple(stack.proxy.shape):
        stack.close()
        raise ValueError("The original stack dimensions changed after the tiles were exported.")
    return stack
