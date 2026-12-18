"""Calibrated TIFF metadata and local volume storage shared by import and export."""

from pathlib import Path
from xml.etree import ElementTree

import tifffile

from .channel_metadata import wavelength_nm

VOLUME_HEADER = "yeasttiles_volume"
VOLUME_FOLDER = "00_processed_volumes"


def file_identity(path):
    path = Path(path)
    stat = path.stat()
    return {"filename": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _um(value, unit):
    factor = {"µm": 1.0, "μm": 1.0, "um": 1.0, "micron": 1.0,
              "micrometer": 1.0, "nm": 0.001, "mm": 1000.0, "cm": 10000.0,
              "m": 1000000.0, "inch": 25400.0}.get(str(unit).lower())
    value = wavelength_nm(value)
    return value * factor if value is not None and factor is not None else None


def tiff_metadata(path):
    """Read explicit Z/Y/X calibration and channel names/wavelengths."""
    with tifffile.TiffFile(path) as tif:
        ij = tif.imagej_metadata or {}
        page = tif.pages[0]
        resolution_unit = page.tags.get("ResolutionUnit")
        unit = {2: "inch", 3: "cm"}.get(
            int(resolution_unit.value) if resolution_unit is not None else 1, ij.get("unit")
        )
        scale = [_um(ij.get("spacing"), ij.get("unit"))]
        for axis in "YX":
            tag = page.tags.get(f"{axis}Resolution")
            numerator, denominator = tag.value if tag is not None else (0, 0)
            pixelsize = denominator / numerator if numerator else None
            scale.append(_um(pixelsize, unit))
        channels = []
        if tif.ome_metadata:
            root = ElementTree.fromstring(tif.ome_metadata)
            pixels = root.find(".//{*}Pixels")
            if pixels is not None:
                for index, axis in enumerate("ZYX"):
                    value = _um(pixels.get(f"PhysicalSize{axis}"), pixels.get(f"PhysicalSize{axis}Unit", "µm"))
                    if value is not None:
                        scale[index] = value
                for ch in pixels.findall("{*}Channel"):
                    info = {"name": ch.get("Name")}
                    for key in ("excitation", "emission"):
                        attr = key.capitalize() + "Wavelength"
                        value = _um(ch.get(attr), ch.get(attr + "Unit", "nm"))
                        if value is not None:
                            info[key + "_wavelength"] = value * 1000
                    channels.append(info)
    return tuple(scale), channels


def enrich_tiff_metadata(path, metadata):
    if Path(path).suffix.lower() not in {".tif", ".tiff"}:
        return metadata
    scale, channels = tiff_metadata(path)
    enriched = {**metadata, "calibrated_scale": scale}
    enriched["scale"] = tuple(
        explicit if explicit is not None else fallback
        for explicit, fallback in zip(scale, metadata.get("scale") or (1, 1, 1))
    )
    if channels:
        enriched["channels"] = channels
    return enriched


def read_volume_header(path):
    with tifffile.TiffFile(path) as tif:
        header = (tif.shaped_metadata or ({},))[0].get(VOLUME_HEADER)
    if header is None:
        raise ValueError("The processed stack is missing its YeastTiles volume metadata.")
    return header


def open_volume(path):
    header = read_volume_header(path)
    mapped = tifffile.memmap(path, mode="r")
    if mapped.ndim != 4:
        raise ValueError("The processed stack must have Z, C, Y, X axes.")
    return mapped[None], header["metadata"]
