"""Export calibrated per-cell OME-TIFFs from original YeastPrep acquisitions."""

import base64
import errno
import gzip
import json
import math
import mmap
import tempfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import tifffile

from .channel_metadata import tile_channel_layout
from .data.annotations import TileAnnotations
from .data.channel_state import default_channel_state
from .source_stack import cell_processed_source, cell_source_stack
from .tile_container import container_and_cell, get_container
from .tile_mask import tile_mask

_FIELD_CACHE_BYTES = 256 * 1024**2
_SOURCE_METADATA = "source_metadata.json"


@dataclass
class StackExportResult:
    directory: Path
    written: int = 0
    errors: list[str] = field(default_factory=list)
    cancelled: bool = False


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _source_metadata(stack):
    metadata = {"reader_metadata": stack.metadata}
    suffix = stack.path.suffix.lower()
    if suffix == ".ims":
        import h5py

        def hdf_metadata(node):
            attributes = dict(node.attrs)
            for key, value in attributes.items():
                # Imaris stores text as HDF5 arrays of single characters.
                if isinstance(value, np.ndarray) and value.dtype == np.dtype("S1"):
                    try:
                        attributes[key] = value.tobytes().decode("utf-8")
                    except UnicodeDecodeError:
                        pass
            record = {"attributes": attributes}
            if isinstance(node, h5py.Dataset):
                record["data"] = node[()]
            return record

        with h5py.File(stack.path, "r") as source:
            native = {"/": hdf_metadata(source)}
            info = source.get("DataSetInfo")
            if info is not None:
                native["/DataSetInfo"] = hdf_metadata(info)

                def collect(name, node):
                    native[f"/DataSetInfo/{name}"] = hdf_metadata(node)

                info.visititems(collect)
        metadata["imaris_header"] = native
    elif suffix == ".czi":
        from aicspylibczi import CziFile

        xml = CziFile(stack.path).meta
        if xml is not None:
            metadata["czi_xml"] = ElementTree.tostring(xml, encoding="unicode")
    elif suffix in {".tif", ".tiff"} and "processing" not in stack.metadata:
        with tifffile.TiffFile(stack.path) as source:
            if source.ome_metadata:
                metadata["ome_xml"] = source.ome_metadata
            if source.imagej_metadata:
                metadata["imagej_header"] = source.imagej_metadata
    return metadata


def _acquisition_sidecars(path):
    originals = {}
    for suffix in ("_metadata.txt", "_full_metadata.txt"):
        sidecar = path.with_name(path.stem + suffix)
        if sidecar.is_file():
            originals[sidecar.name] = base64.b64encode(sidecar.read_bytes()).decode("ascii")
    return originals


def _write_source_metadata(stack, output):
    originals = _acquisition_sidecars(stack.path)
    originals.update(stack.metadata.get("original_sidecars", {}))
    for name, encoded in originals.items():
        if Path(name).name != name or "\\" in name:
            raise ValueError("The acquisition metadata has an invalid sidecar filename.")
        (output / name).write_bytes(base64.b64decode(encoded, validate=True))
    record = {
        "source_file": stack.path.name,
        "source_shape_tzcyx": stack.proxy.shape,
        "source_dtype": str(stack.proxy.dtype),
        "exported_source_frame_index": 0,
        "field_origin_yx": stack.origin,
        "field_shape_yx": stack.field_shape,
        "acquisition_sidecars": list(originals),
        **_source_metadata(stack),
    }
    record = _json_value(record)
    (output / _SOURCE_METADATA).write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Keep each TIFF self-contained when a single crop is copied elsewhere.
    bundle = {"source_metadata": record, "acquisition_sidecar_bytes_base64": originals}
    compressed = gzip.compress(json.dumps(bundle, ensure_ascii=False).encode("utf-8"), mtime=0)
    return base64.b64encode(compressed).decode("ascii")


def _positive_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _ome_metadata(stack, cell_id, origin, metadata_bundle, *, source, blackout, display):
    result = {
        "axes": "ZCYX",
        "Name": cell_id,
        "MapAnnotation": {
            "Namespace": "https://github.com/rosschar/YeastTiles",
            "Value": {
                "Source file": stack.path.name,
                "Source metadata": _SOURCE_METADATA,
                "Source metadata bundle (gzip+base64 JSON)": metadata_bundle,
                "Source frame index": "0",
                "Crop origin Y (px)": str(origin[0]),
                "Crop origin X (px)": str(origin[1]),
                "Export input": source,
                "Blackout outside mask": "true" if blackout else "false",
                "Viewer display settings (JSON)": json.dumps(display, ensure_ascii=False),
            },
        },
    }
    scale = stack.metadata.get("calibrated_scale", stack.metadata.get("scale") or ())
    for axis, value in zip("ZYX", scale):
        size = _positive_number(value)
        if size is not None and (axis != "Z" or stack.n_z > 1):
            result[f"PhysicalSize{axis}"] = size
            result[f"PhysicalSize{axis}Unit"] = "µm"

    original_channels = stack.metadata.get("channels") or []
    channels = []
    for i in range(stack.n_channels):
        original = original_channels[i] if i < len(original_channels) else {}
        channel = {"Name": original.get("name") or f"Channel {i + 1}"}
        colors = display["exported_planes"]
        if str(i) in colors:
            color = str(colors[str(i)]["color"]).removeprefix("#")
            if len(color) == 6:
                try:
                    rgba = int(color, 16) << 8 | 255
                except ValueError:
                    pass
                else:
                    channel["Color"] = rgba if rgba < 2**31 else rgba - 2**32
        for source_key, ome_key in (
            ("excitation_wavelength", "ExcitationWavelength"),
            ("emission_wavelength", "EmissionWavelength"),
        ):
            wavelength = _positive_number(original.get(source_key))
            if wavelength is not None:
                channel[ome_key] = wavelength
                channel[f"{ome_key}Unit"] = "nm"
        channels.append(channel)
    result["Channel"] = channels

    timestamps = stack.metadata.get("timestamps") or ()
    if timestamps and isinstance(timestamps[0], date):
        result["AcquisitionDate"] = timestamps[0].isoformat()
    return result


def _viewer_display(container, stack, saved, source):
    fields = tile_channel_layout(container.metadata)
    recorded = {
        index: state for index, state in saved.items() if index >= 0
    }
    mapped = {
        descriptor["source_index"]: index
        for index, descriptor in reversed(tuple(fields.items())) if descriptor.get("source_index") is not None
    }

    def display(index):
        state = recorded.get(index, default_channel_state(index))
        return {"color": state.color_hex, "visible": state.visible, "contrast": state.clim,
                "opacity": state.opacity, "blend": state.blend_mode}

    planes = {}
    metadata_channels = stack.metadata.get("channels") or []
    is_2d_stage = source == "processed" and "stage" in stack.metadata.get("processing", {})
    for index in range(stack.n_channels):
        if is_2d_stage:
            descriptor = metadata_channels[index] if index < len(metadata_channels) else {}
            slot = mapped.get(descriptor.get("source_index"))
            if slot is None and index < len(fields):
                slot = sorted(fields)[index]
        else:
            slot = mapped.get(index)
        if slot is not None:
            planes[str(index)] = display(slot)
    return {
        "exported_planes": planes,
        "tile_planes": {str(index): display(index) for index in set(fields) | recorded.keys() | {2}},
    }


def _mask_crop(stack, container, cell_id, region):
    mask = tile_mask(container.path / cell_id)
    if mask is None:
        raise ValueError(f"{cell_id}: the tile has no readable segmentation mask.")
    centroid = container.entries[cell_id]["centroid"]
    origin = tuple(round(center) - size // 2 + offset
                   for center, size, offset in zip(centroid, mask.shape, stack.origin))
    aligned = tuple(slice(axis.start - start, axis.stop - start) for axis, start in zip(region, origin))
    return mask[aligned]


def _crop_regions(stack, container, cell_ids):
    regions, errors = {}, []
    for cell_id in cell_ids:
        entry = container.entries.get(cell_id, {})
        centroid = entry.get("centroid")
        shape = entry.get("shape", ())
        if not centroid or len(centroid) != 2 or len(shape) != 3:
            errors.append(f"{cell_id}: missing cell position or tile dimensions. Re-export the packed tiles.")
            continue
        if any(not math.isfinite(coord) or not 0 <= coord < limit
               for coord, limit in zip(centroid, stack.field_shape)):
            errors.append(f"{cell_id}: cell position falls outside the processed field.")
            continue
        regions[cell_id] = stack.raw_crop_region(centroid, shape[-2:])
    return regions, errors


@contextmanager
def _read_crop_area(stack, regions, cancelled):
    """Read each source plane once for this set of cells, with bounded RAM."""
    starts = tuple(min(region[axis].start for region in regions) for axis in range(2))
    stops = tuple(max(region[axis].stop for region in regions) for axis in range(2))
    area = tuple(slice(start, stop) for start, stop in zip(starts, stops))
    shape = (stack.n_z, stack.n_channels, *(stop - start for start, stop in zip(starts, stops)))
    dtype = np.dtype(stack.proxy.dtype)
    byte_count = math.prod(shape) * dtype.itemsize
    with ExitStack() as resources:
        if byte_count > _FIELD_CACHE_BYTES:
            buffer = resources.enter_context(tempfile.TemporaryFile())
            buffer.truncate(byte_count)
            mapping = resources.enter_context(mmap.mmap(buffer.fileno(), byte_count))
            pixels = np.ndarray(shape, dtype=dtype, buffer=mapping)
        else:
            pixels = np.empty(shape, dtype=dtype)
        for z, channel in np.ndindex(shape[:2]):
            if cancelled():
                yield None, starts
                return
            pixels[z, channel] = stack.proxy[0, z, channel, *area]
        yield pixels, starts


def export_3d_tiles(
    directory, *, fovs=(), selected_paths=(), cancelled=lambda: False,
    progress=lambda done, total: None, source="raw", blackout=None,
):
    """Export one OME-TIFF per cell in the requested fields or selection.

    The new export folder groups TIFFs and a source metadata bundle by field.
    A finished tile is committed atomically. Cancellation keeps finished tiles.
    """
    if source not in {"raw", "processed"}:
        raise ValueError("Choose the original input or the processed source for export.")
    grouped = {Path(path).resolve(): None for path in fovs}
    selected = defaultdict(dict)
    for path in selected_paths:
        container, cell_id = container_and_cell(path)
        selected[container.resolve()][cell_id] = None
    for path, ids in selected.items():
        grouped.setdefault(path, tuple(ids))

    jobs, setup_errors = [], []
    for path, ids in grouped.items():
        if cancelled():
            return StackExportResult(Path(directory), cancelled=True)
        try:
            container = get_container(path)
            cell_ids = tuple(container.entries) if ids is None else ids
            if cell_ids:
                jobs.append((container, cell_ids))
        except (OSError, ValueError) as exc:
            setup_errors.append(f"{path.name}: {exc}")
    if not jobs:
        return StackExportResult(Path(directory), errors=setup_errors or ["No cells to export."])

    destination = Path(tempfile.mkdtemp(prefix="tile_stacks_", dir=directory))
    result = StackExportResult(destination, errors=setup_errors)
    total = sum(len(ids) for _, ids in jobs)
    done = 0
    progress(done, total)

    for index, (container, cell_ids) in enumerate(jobs, 1):
        if cancelled():
            break
        stack = None
        before = done
        try:
            stack = cell_source_stack(container) if source == "raw" else cell_processed_source(container)
            annotations = TileAnnotations(str(container.path))
            use_blackout = annotations.blackout if blackout is None else blackout
            display = _viewer_display(container, stack, annotations.display_settings(), source)
            regions, errors = _crop_regions(stack, container, cell_ids)
            result.errors.extend(errors)
            if not regions:
                continue
            output = destination / f"{index:04d}_{container.path.stem}"
            output.mkdir()
            metadata_bundle = _write_source_metadata(stack, output)
            with _read_crop_area(stack, regions.values(), cancelled) as (pixels, starts):
                if pixels is None:
                    break
                with tempfile.TemporaryDirectory(dir=output) as temporary:
                    pending = Path(temporary) / "tile.ome.tif"
                    for cell_id, region in regions.items():
                        if cancelled():
                            break
                        relative = tuple(
                            slice(axis.start - start, axis.stop - start)
                            for axis, start in zip(region, starts)
                        )
                        crop = pixels[..., *relative]
                        if use_blackout:
                            try:
                                mask = _mask_crop(stack, container, cell_id, region)
                            except ValueError as exc:
                                result.errors.append(str(exc))
                                done += 1
                                continue
                            crop = np.where(mask, crop, np.zeros((), dtype=crop.dtype))
                        tifffile.imwrite(
                            pending, crop, ome=True, photometric="minisblack",
                            compression="zlib",
                            metadata=_ome_metadata(
                                stack, cell_id, tuple(axis.start for axis in region), metadata_bundle,
                                source=source, blackout=use_blackout, display=display,
                            ),
                        )
                        pending.replace(output / f"{cell_id}_stack.ome.tif")
                        result.written += 1
                        done += 1
                        progress(done, total)
        except Exception as exc:
            result.errors.append(f"{container.path.name}: {exc}")
            # A write error such as a full or disconnected drive affects later fields too.
            if isinstance(exc, OSError) and exc.errno in {errno.ENOSPC, errno.EDQUOT, errno.EROFS}:
                break
        finally:
            if stack is not None:
                stack.close()
            done = before + len(cell_ids)
            if not cancelled():
                progress(done, total)

    result.cancelled = cancelled()
    return result
