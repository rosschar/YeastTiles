"""PSF metadata controls keep manual settings and follow the chosen channel."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pyvistra")

from qtpy.QtCore import QEventLoop, QTimer  # noqa: E402
from qtpy.QtWidgets import QApplication, QScrollArea, QSplitter, QWidget  # noqa: E402
import numpy as np  # noqa: E402

from yeastprep.core.channels import ChannelSelection  # noqa: E402
from yeastprep.core.combined_tiff import ChannelDescriptor  # noqa: E402
from yeastprep.core.deconvolve import DeconvolveParams, sibling_psfs  # noqa: E402
from yeastprep.core.volume_processing import _psf_for_volume  # noqa: E402
from yeastprep.ui.pages import deconvolve_page, denoise_page  # noqa: E402
from yeastprep.ui.project_tree_panel import ProjectTreePanel  # noqa: E402
from yeastprep.core.psf_metadata import PSFChannel, PSFImageMetadata  # noqa: E402
from yeastprep.ui import psf_calculator_panel  # noqa: E402
from yeastprep.ui import settings  # noqa: E402
from yeastprep.ui.volume_params_panel import VolumeParamsPanel  # noqa: E402


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    widget = psf_calculator_panel.PSFCalculatorPanel()
    yield widget
    widget.shutdown()
    widget.close()
    app.processEvents()


def test_fill_button_reads_current_field_and_channel_changes_use_emission(panel, monkeypatch, tmp_path):
    original = tmp_path / "field.ims"
    stage = tmp_path / "02_denoised" / "field.tiff"
    metadata = PSFImageMetadata(
        original, (PSFChannel(1, "Green", 529.0), PSFChannel(2, "Red", 600.0)),
        na=1.42, immersion_ri=1.518, pixel_xy_um=(0.1, 0.1), axial_range_um=6.0,
    )
    requests = []

    def read(root, path, pattern, brightfield):
        requests.append((root, path, pattern, brightfield))
        return metadata

    monkeypatch.setattr(psf_calculator_panel, "read_psf_image_metadata", read)
    assert not panel.fill_metadata_btn.isEnabled()
    panel.set_image_metadata_source(tmp_path, stage, channels=ChannelSelection(0, 2))
    panel.set_target_spacing(None, zoom=2.0)
    panel.ns_auto.setChecked(False)
    panel.ns.setValue(1.45)
    panel.dz.setValue(0.08)

    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    panel._metadata_task.succeeded.connect(loop.quit)
    panel._metadata_task.failed.connect(loop.quit)
    timer.start(4000)
    panel.fill_metadata_btn.click()
    loop.exec_()
    assert timer.isActive()
    timer.stop()

    assert requests == [(tmp_path, stage, "*.ims", 0)]
    assert panel.fluorescence_channel.currentData().name == "Red"
    assert panel.wavelength.value() == pytest.approx(0.600)
    assert panel.na.value() == pytest.approx(1.42)
    assert panel.ni.value() == pytest.approx(1.518)
    assert panel.ns.isEnabled() and panel.ns.value() == pytest.approx(1.45)
    assert panel.dxy.value() == pytest.approx(0.05)
    assert panel.axial_range.value() == pytest.approx(6.0)
    assert panel.dz.value() == pytest.approx(0.08)

    panel._psf = object()  # a previously computed preview must be computed again
    panel.save_btn.setEnabled(True)
    panel.fluorescence_channel.setCurrentIndex(0)
    assert panel.wavelength.value() == pytest.approx(0.529)
    assert not panel.save_btn.isEnabled()


def test_missing_settings_remain_editable_and_unchanged(panel, tmp_path):
    original = tmp_path / "field.ims"
    panel.set_image_metadata_source(tmp_path, tmp_path / "field.tiff")
    panel._requested_source = panel._metadata_source
    panel.na.setValue(1.31)
    panel.ni.setValue(1.5)
    panel.wavelength.setValue(0.56)
    panel._metadata_loaded(PSFImageMetadata(
        original, (PSFChannel(1, "Unknown marker", None),),
        na=None, immersion_ri=None, pixel_xy_um=None, axial_range_um=None,
    ))
    assert panel.na.isEnabled() and panel.na.value() == pytest.approx(1.31)
    assert panel.ni.isEnabled() and panel.ni.value() == pytest.approx(1.5)
    assert panel.ns.isEnabled() and panel.ns.value() == pytest.approx(1.5)
    assert panel.wavelength.isEnabled() and panel.wavelength.value() == pytest.approx(0.56)
    assert panel.dxy.isEnabled()
    assert "Enter the emission wavelength" in panel.status_label.text()


def test_switching_source_discards_previous_metadata_result(panel, tmp_path):
    panel.set_image_metadata_source(tmp_path, tmp_path / "old.tiff")
    panel._requested_source = panel._metadata_source
    panel.na.setValue(1.25)
    panel.set_image_metadata_source(tmp_path, tmp_path / "new.tiff")
    panel._metadata_loaded(PSFImageMetadata(
        tmp_path / "old.ims", (PSFChannel(1, "Red", 600),),
        na=1.42, immersion_ri=1.518, pixel_xy_um=(0.1, 0.1), axial_range_um=6.0,
    ))
    assert panel.fill_metadata_btn.isEnabled()
    assert panel.fluorescence_channel.count() == 0
    assert panel.na.value() == pytest.approx(1.25)


def test_save_all_volume_psfs_matches_stack_and_routes_by_acquisition_channel(panel, tmp_path, monkeypatch):
    pytest.importorskip("psfkit")
    original = tmp_path / "field.ome.tif"
    spacing = (0.23, 0.11, 0.094)
    panel.set_target_spacing(0.048)
    panel.set_image_metadata_source(tmp_path, original)
    panel._requested_source = panel._metadata_source
    panel.output_mode.setCurrentIndex(1)
    panel._metadata_loaded(PSFImageMetadata(
        original, (PSFChannel(1, "Blue", 445), PSFChannel(2, "Green", 529)),
        na=1.3, immersion_ri=1.515, pixel_xy_um=(spacing[2], spacing[1]),
        axial_range_um=0.8, pixel_z_um=spacing[0],
    ))
    panel.nxy.setValue(16)
    assert not panel.dxy.isEnabled() and not panel.dz.isEnabled()
    monkeypatch.setattr(psf_calculator_panel.QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    volume = VolumeParamsPanel()
    volume.set_channels((
        ChannelDescriptor(0, "Brightfield", "brightfield"),
        ChannelDescriptor(1, "Blue", "fluorescence", 445),
        ChannelDescriptor(2, "Green", "fluorescence", 529),
    ))
    panel.psf_3d_saved.connect(volume.assign_calculated_psf)
    projected = []
    panel.psf_saved.connect(projected.append)

    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    panel._volume_task.succeeded.connect(loop.quit)
    panel._volume_task.failed.connect(loop.quit)
    timer.start(10000)
    panel.save_all_btn.click()
    loop.exec_()
    assert timer.isActive()
    timer.stop()

    blue = tmp_path / "field_psf_ch02_445nm_3d.ome.tif"
    green = tmp_path / "field_psf_ch03_529nm_3d.ome.tif"
    assert volume.params().psf_paths == ((1, str(blue)), (2, str(green)))
    assert not projected
    blue_psf, green_psf = (_psf_for_volume(path, spacing) for path in (blue, green))
    assert blue_psf.shape == green_psf.shape == (5, 17, 17)
    assert blue_psf.sum() == pytest.approx(1)
    assert green_psf.sum() == pytest.approx(1)
    assert not np.allclose(blue_psf, green_psf)

    projected_path = tmp_path / "psf_529nm.tif"
    psf_calculator_panel.save_psf(projected_path, green_psf.sum(axis=0, keepdims=True), (0.1, 0.048, 0.048))
    assert sibling_psfs(projected_path, {1: 445, 2: 529}) == ({2: str(projected_path)}, [])
    panel.output_mode.setCurrentIndex(0)
    assert panel.dxy_match.isEnabled() and panel.dz.isEnabled()
    assert panel.dxy.value() == pytest.approx(0.048)


def test_selecting_one_psf_assigns_and_checks_matching_siblings(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(deconvolve_page, "DeconvolvePreviewPanel", QWidget)
    tree = ProjectTreePanel()
    page = deconvolve_page.DeconvolvePage(tree)
    try:
        page.params_panel.set_params(DeconvolveParams())
        page._set_channel_options((
            ChannelDescriptor(2, "BF", "brightfield"),
            ChannelDescriptor(0, "Blue", "target", 445),
            ChannelDescriptor(1, "Green", "fluorescence", 510),
        ))
        blue = tmp_path / "psf_445nm.tif"
        green = tmp_path / "psf_510nm.tiff"
        blue.touch()
        green.touch()
        page.params_panel.set_psf_path(str(blue))
        params = page.params_panel.params()
        assert params.channels == (1, 2)
        assert params.psf_paths == {1: str(blue), 2: str(green)}
    finally:
        page.psf_calculator_panel.shutdown()
        page.controller.shutdown()
        page.batch_runner.shutdown()
        tree.shutdown()


@pytest.mark.parametrize("view", ["denoise", "deconvolve", "psf"])
def test_processing_settings_and_status_are_reachable_in_a_short_window(view, panel, monkeypatch):
    app = QApplication.instance()
    tree = ProjectTreePanel()
    monkeypatch.setattr(settings, "set_default_deconvolve_params", lambda _: None)
    monkeypatch.setattr(settings, "set_default_denoise_params", lambda _: None)
    monkeypatch.setattr(deconvolve_page, "DeconvolvePreviewPanel", QWidget)
    monkeypatch.setattr(denoise_page, "DenoisePreviewPanel", QWidget)
    if view == "psf":
        page = panel
        page.output_mode.setCurrentIndex(1)
        bottom_action = page.save_all_btn
    else:
        page_type = denoise_page.DenoisePage if view == "denoise" else deconvolve_page.DeconvolvePage
        page = page_type(tree)
        page.params_panel.set_available_channels({i: f"Channel {i + 1}: 529 nm" for i in range(30)})
        bottom_action = page.params_panel.reset_defaults_btn
    try:
        page.resize(850, 425)
        page.show()
        status = page.status_label
        path = "/" + "long_microscope_filename_" * 30 + ".tiff"
        status.setText(f"Could not open {path}\nCheck the settings and try again.\n" * 3)
        app.processEvents()
        scroll = next(area for area in page.findChildren(QScrollArea) if area.isVisible())
        assert scroll.verticalScrollBar().maximum() > 0
        if view != "psf":
            last_channel = page.params_panel.channel_checks[29]
            scroll.ensureWidgetVisible(last_channel)
            assert last_channel.height() >= last_channel.minimumSizeHint().height()
            assert last_channel.visibleRegion().boundingRect() == last_channel.rect()
        scroll.ensureWidgetVisible(bottom_action)
        assert bottom_action.visibleRegion().boundingRect() == bottom_action.rect()

        assert status.horizontalScrollBar().maximum() == 0
        assert status.verticalScrollBar().maximum() > 0
        old_height = status.height()
        splitter = next(splitter for splitter in page.findChildren(QSplitter) if splitter.isVisible())
        splitter.setSizes([120, 280])
        app.processEvents()
        assert status.height() > old_height
        assert path in status.text()
    finally:
        page.close()
        page.shutdown()
        tree.shutdown()
        app.processEvents()
