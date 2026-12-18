"""Read original microscopy planes aligned with a YeastPrep cell crop."""

from pathlib import Path

from .tiff_source import enrich_tiff_metadata, file_identity, open_volume, read_volume_header, VOLUME_FOLDER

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
        elif isinstance(self.proxy, np.memmap):
            self.proxy._mmap.close()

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
    if not matches and filename is None:
        matches = [
            path for path in Path(root).iterdir()
            if path.is_file() and path.stem == stem and path.suffix.lower() in {".tif", ".tiff"}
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
        return SourceStack(proxy, path, field_shape, names, metadata=enrich_tiff_metadata(path, metadata))
    except Exception:
        close = getattr(proxy, "close", None)
        if close is not None:
            close()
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
    recorded = (container.metadata.get("direct_input") or {}).get("source")
    if recorded is not None and file_identity(stack.path) != recorded:
        stack.close()
        raise ValueError("The original source changed after tiling. Re-export the tiles before exporting TIFFs.")
    expected = container.metadata.get("raw_shape")
    if expected is not None and tuple(expected) != tuple(stack.proxy.shape):
        stack.close()
        raise ValueError("The original stack dimensions changed after the tiles were exported.")
    return stack


def _recorded_file(directory, record):
    filename = record.get("filename")
    if not filename or Path(filename).name != filename:
        raise ValueError("The tile has an invalid recorded source filename.")
    path = directory / filename
    if not path.is_file():
        raise ValueError(f"The recorded source {path.name} is unavailable.")
    actual = file_identity(path)
    if any(actual[key] != record.get(key) for key in actual):
        raise ValueError(f"{path.name} changed after tiling. Re-export the tiles before exporting TIFFs.")
    return path


def cell_processed_source(container):
    """Resolve the exact volume or 2D stage image used to create these tiles."""
    from .channel_metadata import tile_channel_layout
    from .stack_export import _acquisition_sidecars, _source_metadata
    import tifffile

    root = container.path.parent.parent
    direct = container.metadata.get("direct_input") or {}
    field_shape = container.metadata.get("field_shape")
    if not field_shape:
        raise ValueError("The field geometry is unavailable. Re-export the tiles first.")
    if direct.get("volume_requested"):
        volume = direct.get("volume")
        if volume is None:
            _recorded_file(root, direct["source"])
            stack = cell_source_stack(container)
            stack.metadata = {**stack.metadata, "processing": {}}
            return stack
        path = _recorded_file(root / VOLUME_FOLDER, volume)
        header = read_volume_header(path)
        data, meta = open_volume(path)
        return SourceStack(data, path, field_shape, metadata={
            **meta, "processing": header["processing"], "original_source": header["source"],
            "original_acquisition_metadata": header.get("acquisition"),
            "original_sidecars": header.get("sidecars", {}),
        })

    info = container.metadata.get("source_view")
    if not info:
        raise ValueError("The processed source is not recorded in these tiles. Re-export the packed tiles first.")
    stage = info.get("stage")
    if stage not in {"00_direct", "01_reduced", "02_denoised", "03_deconvolved"}:
        raise ValueError("The recorded 2D source does not identify a YeastPrep stage.")
    path = _recorded_file(root / stage, info)
    with tifffile.TiffFile(path) as tif:
        # Stage TIFFs are uncompressed on disk. Read only the requested
        # crop area when the image can be memory-mapped.
        ij = tif.imagej_metadata or {}
        view_metadata = {key: value for key, value in ij.items() if key != "yeastprep_channels"}
        try:
            data = tifffile.memmap(path, mode="r")
        except ValueError:
            data = tif.asarray()
    if data.ndim == 2:
        data = data[None]
    if data.ndim != 3:
        raise ValueError("The recorded processed image is not a 2D channel stack.")

    layout = tile_channel_layout(container.metadata)
    ordered_planes = sorted(layout)
    # Extra projections from legacy tile exports can extend past the stage image.
    descriptors = info.get("channels") or [layout[plane] for plane in ordered_planes[:data.shape[0]]]
    channels = [
        {"name": channel.get("name"), "emission_wavelength": channel.get("emission_nm"),
         "source_index": channel.get("source_index")}
        for channel in descriptors
    ]
    try:
        original = cell_source_stack(container)
    except (OSError, RuntimeError, ValueError):
        original = None
    if original is not None:
        try:
            original_metadata = original.metadata.get("channels") or ()
            for channel in channels:
                index = channel["source_index"]
                if index is not None and index < len(original_metadata):
                    extra = original_metadata[index]
                    channel.update({key: value for key, value in extra.items() if channel.get(key) is None})
            original_info = {"file": original.path.name, **_source_metadata(original)}
            originals = _acquisition_sidecars(original.path)
            field_origin = original.origin
        finally:
            original.close()
    else:
        original_info = None
        originals = {}
        field_origin = None
    metadata = enrich_tiff_metadata(path, {
        "channels": channels, "processing": {"stage": stage, "view": view_metadata},
        "original_acquisition_metadata": original_info, "original_field_origin_yx": field_origin,
        "original_sidecars": originals,
    })
    metadata["channels"] = channels
    return SourceStack(data[None, None], path, field_shape, metadata=metadata)
