"""Read the acquisition settings needed to populate the PSF calculator."""

import math
import re
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import tifffile

from tileclass.source_stack import RAW_EXTENSIONS
from tileclass.tiff_source import tiff_metadata

from .channels import is_brightfield_name


@dataclass(frozen=True)
class PSFChannel:
    index: int
    name: str
    emission_nm: float | None


@dataclass(frozen=True)
class PSFImageMetadata:
    source: Path
    channels: tuple[PSFChannel, ...]
    na: float | None
    immersion_ri: float | None
    pixel_xy_um: tuple[float, float] | None
    axial_range_um: float | None
    pixel_z_um: float | None = None

    @property
    def spacing_zyx(self) -> tuple[float, float, float] | None:
        if self.pixel_z_um is None or self.pixel_xy_um is None:
            return None
        dx, dy = self.pixel_xy_um
        return self.pixel_z_um, dy, dx


@dataclass(frozen=True)
class _Acquisition:
    channels: list[dict]
    scale: tuple
    n_z: int
    na: float | None = None
    immersion_ri: float | None = None
    axial_range_um: float | None = None


def _positive(value):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _single_number(values):
    values = {number for value in values if (number := _positive(value)) is not None}
    return values.pop() if len(values) == 1 else None


def _original_path(project_root, stage_path, raw_pattern):
    stage_path = Path(stage_path)
    project_root = Path(project_root)
    extensions = RAW_EXTENSIONS | {".tif", ".tiff"}
    if stage_path.parent == project_root and stage_path.suffix.lower() in extensions and stage_path.is_file():
        return stage_path
    matches = [
        path for path in project_root.iterdir()
        if path.suffix.lower() in extensions and path.stem.removesuffix(".ome") == stage_path.stem.removesuffix(".ome")
        and path.is_file()
    ]
    preferred = [path for path in matches if fnmatch(path.name, raw_pattern)]
    matches = preferred or matches
    if len(matches) == 1:
        return matches[0]
    stem = Path(stage_path).stem
    if not matches:
        raise ValueError(f"No original image found for {stem}. Open its YeastPrep project.")
    raise ValueError(f"Several original image files match {stem}. Check the project's raw format setting.")


def _read_tiff(path):
    from xml.etree import ElementTree

    scale, channels = tiff_metadata(path)
    na = ni = None
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        sizes = dict(zip(series.axes, series.shape))
        if tif.ome_metadata:
            root = ElementTree.fromstring(tif.ome_metadata)
            image = root.find("{*}Image")
            settings = image.find("{*}ObjectiveSettings") if image is not None else None
            instrument = image.find("{*}InstrumentRef") if image is not None else None
            objectives = root.findall("{*}Instrument/{*}Objective")
            if instrument is not None:
                objectives = [
                    obj for node in root.findall("{*}Instrument") if node.get("ID") == instrument.get("ID")
                    for obj in node.findall("{*}Objective")
                ]
            if settings is not None:
                ni = _positive(settings.get("RefractiveIndex"))
                objectives = [obj for obj in objectives if obj.get("ID") == settings.get("ID")]
            if len(objectives) == 1:
                na = _positive(objectives[0].get("LensNA"))
    return _Acquisition(channels or [{} for _ in range(sizes.get("C", 1))],
                        scale, sizes.get("Z", 1), na, ni)


def _read_ims(path):
    import h5py
    from pyvistra.io import load_image

    proxy, metadata = load_image(str(path))
    try:
        channels = metadata.get("channels") or []
        scale = metadata["scale"]
        n_z = proxy.shape[1]
    finally:
        proxy.close()

    with h5py.File(path, "r") as handle:
        image = handle.get("DataSetInfo/Image")
        if image is None:
            return _Acquisition(channels, (None, None, None), n_z)

        def value(key):
            raw = image.attrs.get(key)
            if getattr(getattr(raw, "dtype", None), "kind", None) == "S":
                return raw.tobytes()
            return raw

        def extent(axis):
            try:
                return _positive(float(value(f"ExtMax{axis}")) - float(value(f"ExtMin{axis}")))
            except (TypeError, ValueError):
                return None

        na = _positive(value("NumericalAperture"))
        ni = _positive(value("ImmersionRefractiveIndex"))
        calibrated = tuple(spacing if extent(axis) is not None else None
                           for axis, spacing in zip((2, 1, 0), scale))
        return _Acquisition(channels, calibrated, n_z, na, ni, extent(2) if n_z > 1 else None)


def _read_czi(path):
    from aicspylibczi import CziFile
    from pyvistra.io import load_image

    proxy, metadata = load_image(str(path))
    try:
        channels = metadata.get("channels") or []
        n_z = proxy.shape[1]
    finally:
        proxy.close()

    xml = CziFile(path).meta
    if xml is None:
        return _Acquisition(channels, (None, None, None), n_z)
    scales = {
        node.get("Id"): value * 1e6
        for node in xml.findall(".//Scaling/Items/Distance")
        if (value := _positive(node.findtext("Value"))) is not None
    }
    objectives = xml.findall(".//Instrument/Objectives/Objective")
    settings = xml.find(".//Image/ObjectiveSettings")
    active_id = settings.get("Id") if settings is not None else None
    active = [node for node in objectives if node.get("Id") == active_id] if active_id else objectives
    na = _positive(active[0].findtext("LensNA")) if len(active) == 1 else None
    ni = _positive(settings.findtext("RefractiveIndex")) if settings is not None else None
    return _Acquisition(channels, tuple(scales.get(axis) for axis in "ZYX"), n_z, na, ni)


def _read_nd2(path):
    import nd2

    with nd2.ND2File(path) as reader:
        records = getattr(reader.metadata, "channels", None) or []
        channels = [
            {"name": record.channel.name, "emission_wavelength": record.channel.emissionLambdaNm}
            for record in records
        ]
        if not channels:
            channels = [{} for _ in range(reader.sizes.get("C", 1))]
        voxel = reader.voxel_size()
        na = _single_number(record.microscope.objectiveNumericalAperture for record in records)
        ni = _single_number(getattr(record.microscope, "immersionRefractiveIndex", None)
                            for record in records)
        return _Acquisition(channels, (voxel.z, voxel.y, voxel.x), reader.sizes.get("Z", 1), na, ni)


def _sidecar_optics(path):
    def values(text, pattern):
        return re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)

    texts = []
    for suffix in ("_metadata.txt", "_full_metadata.txt"):
        sidecar = path.with_name(path.stem + suffix)
        if sidecar.is_file():
            data = sidecar.read_bytes()
            encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            texts.append(data.decode(encoding, errors="replace"))
    text = "\n".join(texts)
    na = _single_number(values(text, r"(?:^\s*Numerical Aperture\s*:\s*|DisplayName=ConsolidatedLensNumericalAperture,\s*Value=)([\d.]+)"))
    ni = _single_number(values(text, r"(?:^\s*Immersion Refractive Index\s*:\s*|DisplayName=ConsolidatedImmersionRefractiveIndex,\s*Value=)([\d.]+)"))
    step = _single_number(values(text, r"^\s*StepSize\s*=\s*([\d.]+)\s*$"))
    count = _single_number(values(text, r"^\s*StepCount\s*=\s*(\d+)\s*$"))
    axial_range = step * (count - 1) if step and count and count > 1 else None
    return na, ni, axial_range


def read_psf_image_metadata(project_root, stage_path, raw_pattern="*.ims", brightfield=None):
    """Resolve the opened field's raw image and read its settings without loading a volume."""
    source = _original_path(project_root, stage_path, raw_pattern)
    readers = {".ims": _read_ims, ".czi": _read_czi, ".nd2": _read_nd2,
               ".tif": _read_tiff, ".tiff": _read_tiff}
    acquisition = readers[source.suffix.lower()](source)
    sidecar_na, sidecar_ni, sidecar_range = _sidecar_optics(source)
    dz, dy, dx = (_positive(value) for value in acquisition.scale)
    axial_span = acquisition.axial_range_um
    if axial_span is None and dz and acquisition.n_z > 1:
        axial_span = dz * (acquisition.n_z - 1)
    channels = []
    for index, channel in enumerate(acquisition.channels):
        name = str(channel.get("name") or f"Channel {index + 1}")
        if index == brightfield or is_brightfield_name(name):
            continue
        channels.append(PSFChannel(index, name, _positive(channel.get("emission_wavelength"))))
    return PSFImageMetadata(
        source=source, channels=tuple(channels), na=acquisition.na or sidecar_na,
        immersion_ri=acquisition.immersion_ri or sidecar_ni,
        pixel_xy_um=(dx, dy) if dx and dy else None,
        axial_range_um=sidecar_range or axial_span,
        pixel_z_um=dz if acquisition.n_z > 1 else None,
    )
