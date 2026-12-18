"""Synthetic coverage of volume processing, co-registered masks and calibrated exports."""

from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile

from tileclass.data.annotations import TileAnnotations
from tileclass.data.channel_state import ChannelState
from tileclass.source_stack import cell_processed_source
from tileclass.stack_export import export_3d_tiles
from tileclass.tiff_source import VOLUME_FOLDER, open_volume
from tileclass.tile_container import TileContainer
from yeastprep.core import volume_processing
from yeastprep.core.combined_tiff import read_processed_tiff
from yeastprep.core.deconvolution import deconvolve
from yeastprep.core.direct_input import DirectInputParams, prepare_direct_input
from yeastprep.core.project import STAGE_DIRECT, STAGE_VOLUME
from yeastprep.core.segmentation import seg_npy_path
from yeastprep.core.tiles import TileParams, export_tiles
from yeastprep.core.volume_processing import VolumeParams, prepare_volume


def _write_source(path):
    stack = np.arange(3 * 2 * 24 * 25, dtype=np.uint16).reshape(3, 2, 24, 25) + 100
    tifffile.imwrite(path, stack, ome=True, photometric="minisblack", metadata={
        "axes": "ZCYX", "PhysicalSizeZ": 0.4, "PhysicalSizeY": 0.12, "PhysicalSizeX": 0.1,
        "Channel": {"Name": ["Brightfield", "Green"], "EmissionWavelength": [None, 525]},
    })
    return stack


def _tile_view(view, project):
    planes, _, _ = read_processed_tiff(view)
    mask = np.zeros(planes[0].shape, dtype=np.int32)
    mask[:5, :7] = 1  # near the edge, crop clips before masking
    mask[6:10, 9:12] = 2
    sidecar = seg_npy_path(view)
    sidecar.parent.mkdir(parents=True)
    np.save(sidecar, {"masks": mask})
    out = project / "05_tiles"
    result = export_tiles(view, out, TileParams(size=16))
    assert result.success, result.error
    return TileContainer(out / "field.tiles"), mask


def _export(tmp_path, container, source, blackout=None):
    cell = str(container.path / "field_cell00001")
    result = export_3d_tiles(tmp_path, selected_paths=(cell,), source=source, blackout=blackout)
    assert result.written == 1, result.errors
    return next(result.directory.rglob("*.ome.tif"))


def test_3d_processing_preserves_z_and_exports_raw_or_processed(tmp_path, monkeypatch):
    source = tmp_path / "field.tif"
    raw = _write_source(source)
    (tmp_path / "field_metadata.txt").write_text("Microscope settings", encoding="utf-8")
    params = VolumeParams(denoise_channels=(1,), steps=2)
    calls = []

    def denoise(image, steps):
        calls.append(steps)
        return image.astype(np.float32) + 17

    monkeypatch.setattr(volume_processing, "denoise_image", denoise)
    volume = prepare_volume(source, tmp_path / VOLUME_FOLDER, params)
    assert calls == [2, 2, 2]
    assert prepare_volume(source, tmp_path / VOLUME_FOLDER, params) == volume
    full, metadata = open_volume(volume)
    assert full.shape == (1, *raw.shape)
    np.testing.assert_array_equal(full[0, :, 0], raw[:, 0])
    np.testing.assert_array_equal(full[0, :, 1], raw[:, 1] + 17)
    assert metadata["scale"] == [0.4, 0.12, 0.1]
    full._mmap.close()

    view = prepare_direct_input(
        source, tmp_path / STAGE_VOLUME, DirectInputParams(z_view="maximum"),
        volume_requested=True, volume_path=volume,
    )
    planes, _, _ = read_processed_tiff(view)
    np.testing.assert_array_equal(planes[1], raw[:, 1].max(axis=0) + 17)
    container, mask = _tile_view(view, tmp_path)
    annotations = TileAnnotations(str(container.path))
    annotations.set_display_settings({1: ChannelState(color_hex="#ff6010", opacity=0.7, visible=False)})
    annotations.set_blackout(True)
    processed_source = cell_processed_source(container)
    try:
        region = processed_source.raw_crop_region(container.entries["field_cell00001"]["centroid"], (16, 16))
    finally:
        processed_source.close()

    processed = _export(tmp_path, container, "processed", blackout=False)
    raw_export = _export(tmp_path, container, "raw")
    assert processed.with_name("field_metadata.txt").read_text(encoding="utf-8") == "Microscope settings"
    with tifffile.TiffFile(processed) as tif:
        expected = raw[..., *region].astype(np.float32)
        expected[:, 1] += 17
        np.testing.assert_array_equal(tif.asarray(), expected)
        xml = ElementTree.fromstring(tif.ome_metadata)
        pixels = xml.find(".//{*}Pixels")
        assert [float(pixels.get(f"PhysicalSize{axis}")) for axis in "ZYX"] == [0.4, 0.12, 0.1]
        assert float(pixels.findall("{*}Channel")[1].get("EmissionWavelength")) == 525
        assert pixels.findall("{*}Channel")[1].get("Color") is not None
        fields = {item.get("K"): item.text for item in xml.findall(".//{*}M")}
        assert '"visible": false' in fields["Viewer display settings (JSON)"]
    np.testing.assert_array_equal(
        tifffile.imread(raw_export), np.where(mask[region] == 1, raw[..., *region], 0)
    )
    np.testing.assert_array_equal(tifffile.imread(source), raw)


@pytest.mark.parametrize("keep_stack", [False, True])
def test_export_processed_view_without_running_preprocessing(tmp_path, keep_stack):
    source = tmp_path / "field.tif"
    raw = _write_source(source)
    assert prepare_volume(source, tmp_path / VOLUME_FOLDER, VolumeParams()) is None
    view = prepare_direct_input(
        source, tmp_path / (STAGE_VOLUME if keep_stack else STAGE_DIRECT),
        DirectInputParams(z_view="slice", slice_number=2), volume_requested=keep_stack,
    )
    container, _ = _tile_view(view, tmp_path)
    output = _export(tmp_path, container, "processed")
    with tifffile.TiffFile(output) as tif:
        pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        assert int(pixels.get("SizeZ")) == (raw.shape[0] if keep_stack else 1)
        assert float(pixels.get("PhysicalSizeX")) == 0.1


def test_calibrated_3d_psf_and_solver(tmp_path):
    z, y, x = np.mgrid[-1:2, -1:2, -1:2]
    psf = np.exp(-(z*z + y*y + x*x)).astype(np.float32)
    path = tmp_path / "green.tif"
    tifffile.imwrite(path, psf, ome=True, photometric="minisblack", metadata={
        "axes": "ZYX", "PhysicalSizeZ": 0.4, "PhysicalSizeY": 0.12, "PhysicalSizeX": 0.1,
    })
    with pytest.raises(ValueError, match="PSF Z spacing"):
        volume_processing._psf_for_volume(path, (0.8, 0.12, 0.1))
    calibrated = volume_processing._psf_for_volume(path, (0.4, 0.12, 0.1))
    image = np.full((8, 12, 13), 20.0, dtype=np.float32)
    image[3:5, 4:7, 4:7] += 30
    result = deconvolve(image, calibrated, device="cpu", background=3, num_iter=2).restored
    assert tuple(result.shape) == image.shape
    assert np.isfinite(result.numpy()).all()

    source = tmp_path / "field.tif"
    raw = _write_source(source)
    saved = prepare_volume(
        source, tmp_path / VOLUME_FOLDER,
        VolumeParams(psf_paths=((1, str(path)),), camera_offset=3, num_iter=2),
    )
    processed, _ = open_volume(saved)
    try:
        np.testing.assert_array_equal(processed[0, :, 0], raw[:, 0])
        assert np.isfinite(processed[0, :, 1]).all()
        assert not np.array_equal(processed[0, :, 1], raw[:, 1])
    finally:
        processed._mmap.close()
