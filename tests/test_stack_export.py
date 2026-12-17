"""Round-trip source crops without relying on one of the lab's images."""

import base64
import gzip
import json
from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile

from tileclass import stack_export
from tileclass.stack_export import export_3d_tiles
from tileclass.tile_container import write_container


def make_acquisition(root, stem):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("pyvistra")
    path = root / f"{stem}.ims"
    pixels = np.arange(2 * 3 * 2 * 10 * 14, dtype=np.uint16).reshape(2, 3, 2, 10, 14) + 300
    with h5py.File(path, "w") as h5:
        for t in range(pixels.shape[0]):
            for c in range(pixels.shape[2]):
                h5.create_dataset(
                    f"DataSet/ResolutionLevel 0/TimePoint {t}/Channel {c}/Data",
                    data=pixels[t, :, c],
                )
        info = h5.create_group("DataSetInfo")
        im = info.create_group("Image")
        for idx, extent in enumerate((2.8, 3.0, 1.2)):
            im.attrs[f"ExtMin{idx}"] = b"0"
            im.attrs[f"ExtMax{idx}"] = str(extent).encode()
        info.create_group("TimeInfo").attrs["TimePoint1"] = b"2026-12-17 10:12:13"
        info.create_group("Custom").attrs["Device"] = np.frombuffer(b"Camera A", dtype="S1")
        info.create_group("Channel 0").attrs["Name"] = b"Brightfield"
        channel = info.create_group("Channel 1")
        channel.attrs["Name"] = b"mNeonGreen"
        channel.attrs["EmissionWavelength"] = b"529"
    sidecar = b"Instrument metadata\r\nStepSize=0.4\r\n"
    (root / f"{stem}_full_metadata.txt").write_bytes(sidecar)
    return pixels, sidecar


def make_tiles(root, stem):
    tile_folder = root / "05_tiles"
    tile_folder.mkdir(exist_ok=True)
    path = tile_folder / f"{stem}.tiles"
    cells = []
    for i, centroid in enumerate(([5, 5], [0, 0]), 1):
        cells.append((f"{stem}_cell{i:05d}", i, np.zeros((3, 6, 6), np.uint8), {"centroid": centroid}))
    write_container(path, cells, metadata={"field_shape": [8, 8]})
    return path


def test_selected_cell_preserves_pixels_axes_and_source_metadata(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    stem = "wt_0hr_fov1"
    original, sidecar = make_acquisition(root, stem)
    container = make_tiles(root, stem)
    cell_id = f"{stem}_cell00001"
    ref = str(container / cell_id)
    # Exercise the disk-backed cache path on a small input.
    monkeypatch.setattr(stack_export, "_FIELD_CACHE_BYTES", 1)
    exported = export_3d_tiles(tmp_path, selected_paths=[ref, ref])
    assert exported.written == 1
    assert not exported.errors

    path, = exported.directory.glob("*/*.ome.tif")
    assert path.name == f"{cell_id}_stack.ome.tif"
    with tifffile.TiffFile(path) as tif:
        a = tif.asarray()
        assert tif.series[0].axes == "ZCYX"
        np.testing.assert_array_equal(a, original[0, :, :, 3:9, 5:11])
        assert a.dtype == np.uint16

        tree = ElementTree.fromstring(tif.ome_metadata)
        pixels = tree.find(".//{*}Pixels")
        for axis, value in {"X": 0.2, "Y": 0.3, "Z": 0.4}.items():
            assert float(pixels.attrib[f"PhysicalSize{axis}"]) == pytest.approx(value)
            assert pixels.attrib[f"PhysicalSize{axis}Unit"] == "µm"
        channels = pixels.findall("{*}Channel")
        assert [ch.attrib["Name"] for ch in channels] == ["Brightfield", "mNeonGreen"]
        assert "EmissionWavelength" not in channels[0].attrib
        assert channels[1].attrib["EmissionWavelength"] == "529.0"
        assert tree.find(".//{*}AcquisitionDate").text == "2026-12-17T10:12:13"
        provenance = {m.attrib["K"]: m.text for m in tree.findall(".//{*}MapAnnotation//{*}M")}
        assert provenance["Crop origin Y (px)"] == "3"
        assert provenance["Crop origin X (px)"] == "5"
        assert provenance["Source metadata"] == "source_metadata.json"
        bundle = json.loads(gzip.decompress(base64.b64decode(
            provenance["Source metadata bundle (gzip+base64 JSON)"]
        )))
        assert base64.b64decode(
            bundle["acquisition_sidecar_bytes_base64"][f"{stem}_full_metadata.txt"]
        ) == sidecar

    metadata = json.loads((path.parent / "source_metadata.json").read_text())
    assert bundle["source_metadata"] == metadata
    assert metadata["source_shape_tzcyx"] == [2, 3, 2, 10, 14]
    assert metadata["imaris_header"]["/DataSetInfo/Custom"]["attributes"]["Device"] == "Camera A"
    assert (path.parent / f"{stem}_full_metadata.txt").read_bytes() == sidecar


def test_batch_exports_multiple_fields_and_reports_missing_source(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    early = make_tiles(root, "wt_0hr")
    late = make_tiles(root, "wt_12hr")
    missing = make_tiles(root, "wt_24hr")
    original, _ = make_acquisition(root, early.stem)
    make_acquisition(root, late.stem)

    result = export_3d_tiles(tmp_path, fovs=[early, missing, late, early])
    assert result.written == 4
    assert len(result.errors) == 1
    assert "wt_24hr" in result.errors[0]
    written = sorted(path.name for path in result.directory.glob("*/*.ome.tif"))
    assert written == [f"{fov}_cell{i:05d}_stack.ome.tif" for fov in ("wt_0hr", "wt_12hr") for i in (1, 2)]
    near_edge, = result.directory.glob("*/wt_0hr_cell00002_stack.ome.tif")
    np.testing.assert_array_equal(tifffile.imread(near_edge), original[0, :, :, :4, :6])


def test_batch_cancel_leaves_completed_tiles(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    container = make_tiles(root, "wt_0hr")
    make_acquisition(root, container.stem)
    state = {"done": False}

    def progress(done, _total):
        state["done"] = done > 0

    result = export_3d_tiles(
        tmp_path, fovs=[container], progress=progress, cancelled=lambda: state["done"]
    )
    assert result.cancelled
    assert result.written == 1
    assert len(list(result.directory.glob("*/*.ome.tif"))) == 1
