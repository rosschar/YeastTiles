"""Direct-source views use synthetic images and a stub segmentation model."""

import numpy as np
import pytest
from pyvistra.io import save_tiff

from tileclass.tile_container import TileContainer
from tileclass.source_stack import cell_source_stack
from tileclass.training.channels import tile_input_options
from tileclass.training.dataset import load_masked_crop
from yeastprep.core.combined_tiff import load_brightfield_channel, read_direct_input, read_processed_tiff
from yeastprep.core.direct_input import DirectInputParams, prepare_direct_input, preview_direct_input
from yeastprep.core.project import ProjectConfig, ProjectPaths, STAGE_DIRECT, STAGE_VOLUME, resolve_2d_source
from yeastprep.core.segmentation import SegmentProcessResult, seg_npy_path
from yeastprep.core.stages import STAGE_RAW
from yeastprep.core.tiles import TileParams, export_tiles


def test_direct_views_preserve_pixels_channel_order_and_original_file(tmp_path):
    source = tmp_path / "field.tiff"
    data = np.arange(2 * 3 * 2 * 8 * 10, dtype=np.float32).reshape(2, 3, 2, 8, 10) / 3
    save_tiff(source, data, input_axes="TZCYX", scale=(0.4, 0.1, 0.2))
    original = source.read_bytes()

    fixed = DirectInputParams(channel=1, z_view="slice", slice_number=1)
    image, _, chosen, n_z = preview_direct_input(source, fixed)
    assert (chosen, n_z) == (1, 3)
    np.testing.assert_array_equal(image, data[0, 0, 1])

    params = DirectInputParams(channel=1, z_view="maximum")
    view = prepare_direct_input(source, tmp_path / STAGE_DIRECT, params)
    channels, scale, descriptors = read_processed_tiff(view)
    assert [item.source_index for item in descriptors] == [1, 0]
    np.testing.assert_array_equal(channels[0], data[0, :, 1].max(axis=0))
    np.testing.assert_array_equal(channels[1], data[0, :, 0].max(axis=0))
    np.testing.assert_array_equal(load_brightfield_channel(view), channels[0])
    assert scale == pytest.approx((0.4, 0.1, 0.2))
    assert read_direct_input(view)["z_index"] is None
    assert prepare_direct_input(source, view.parent, params) == view
    saved = view.read_bytes()
    with pytest.raises(ValueError, match="already has a direct view"):
        prepare_direct_input(source, view.parent, fixed)
    assert source.read_bytes() == original
    assert view.read_bytes() == saved
    assert not (tmp_path / "01_reduced").exists()


def test_single_channel_direct_segmentation_and_tile_export(tmp_path, monkeypatch):
    from yeastprep.ui import worker
    from yeastprep.core.segmentation import SegmentationParams

    paths = ProjectPaths(tmp_path)
    source = tmp_path / "field.tif"
    image = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    save_tiff(source, image, input_axes="YX")

    def segment(view, _model, _params):
        np.testing.assert_array_equal(load_brightfield_channel(view), image)
        mask = np.zeros_like(image, dtype=np.int32)
        mask[8:20, 8:20] = 1
        destination = seg_npy_path(view)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, {"masks": mask})
        return SegmentProcessResult(path=view, success=True, seg_path=destination, n_cells=1)

    monkeypatch.setattr(worker, "segment_and_save", segment)
    folder = paths.stage_dir(STAGE_DIRECT)
    batch = worker.SegmentationBatchWorker([source], SegmentationParams(), direct_folder=folder)
    result = batch._process(source)
    assert result.success and result.path == source
    assert export_tiles(folder / "field.tiff", paths.tiles, TileParams(size=16)).success
    container = TileContainer(paths.tiles / "field.tiles")
    assert container.metadata["raw_filename"] == source.name
    assert container.metadata["acquisition_channels"][1] is None
    assert tile_input_options([container.path])[1] == ("channel_1",)
    cell = container.path / "field_cell00001"
    assert load_masked_crop(cell, ("channel_1",)).shape == (1, 16, 16)
    with pytest.raises(ValueError, match="legacy"):
        load_masked_crop(cell)
    stack = cell_source_stack(container)
    try:
        assert stack.path == source
        assert (stack.n_channels, stack.n_z) == (1, 1)
    finally:
        stack.close()


def test_direct_mode_is_explicit_and_configuration_round_trips(tmp_path):
    from yeastprep.core.project import load_project_config, save_project_config
    from yeastprep.core.project_scan import scan_project

    paths = ProjectPaths(tmp_path)
    source = tmp_path / "field.tiff"
    save_tiff(source, np.zeros((8, 8), dtype=np.uint16), input_axes="YX")
    config = ProjectConfig(
        raw_pattern="*.tiff", segmentation_source_stage=STAGE_DIRECT,
        direct_input_params=DirectInputParams(channel=0, z_view="slice", slice_number=1),
    )
    save_project_config(tmp_path, config)
    restored = load_project_config(tmp_path)
    assert restored.direct_input_params == config.direct_input_params
    assert resolve_2d_source(paths) is None
    snapshot = scan_project(str(tmp_path), restored.raw_pattern, restored.segmentation_source_stage, (STAGE_RAW, STAGE_DIRECT))
    assert snapshot.active_2d_stage == STAGE_DIRECT
    assert snapshot.stages[STAGE_RAW].leaves[0].path == str(source)


@pytest.mark.parametrize("stage", [STAGE_DIRECT, STAGE_VOLUME])
def test_direct_segmentation_page_routes_and_honors_raw_checkboxes(tmp_path, monkeypatch, stage):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtCore import QEventLoop, Qt, QTimer
    from qtpy.QtWidgets import QApplication, QWidget
    from yeastprep.ui.pages import segmentation_page
    from yeastprep.ui.project_tree_panel import ProjectTreePanel
    from yeastprep.ui.selection_actions import actions_for_selection
    from yeastprep.core.project import save_project_config

    class StubPreview(QWidget):
        def set_data(self, *_args):
            pass

        def clear(self):
            pass

    def wait_until(ready):
        timer = QTimer()
        loop = QEventLoop()
        timer.timeout.connect(lambda: loop.quit() if ready() else None)
        timer.start(10)
        QTimer.singleShot(4000, loop.quit)
        loop.exec()
        timer.stop()
        assert ready()

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(segmentation_page, "SegmentationPreviewPanel", StubPreview)
    source = tmp_path / "field.tiff"
    save_tiff(source, np.ones((8, 8), dtype=np.uint16), input_axes="YX")
    save_project_config(tmp_path, ProjectConfig(raw_pattern="*.tiff", segmentation_source_stage=stage))
    tree = ProjectTreePanel()
    page = segmentation_page.SegmentationPage(tree)
    try:
        tree.set_project_root(str(tmp_path))
        wait_until(lambda: bool(tree.all_paths_for_stage(STAGE_RAW)))
        action = actions_for_selection(STAGE_RAW, str(source), tree)[0]
        assert action.mode == "direct"
        page.load_selection(STAGE_RAW, str(source), action.mode)
        wait_until(lambda: page._last_focal_slice is not None)
        assert page.direct_channel.itemText(1).startswith("Channel 1:")
        assert page.volume_controls.isHidden() == (stage == STAGE_DIRECT)
        assert page.segment_btn.isEnabled()
        tree._stage_items[STAGE_RAW].child(0).setCheckState(0, Qt.Unchecked)
        assert not page.segment_btn.isEnabled()
        assert not (tmp_path / STAGE_DIRECT).exists()
    finally:
        page._direct_preview.shutdown()
        page.controller.shutdown()
        page.batch_runner.shutdown()
        tree.shutdown()
        page.close()
        tree.close()
        app.processEvents()


def test_project_tree_switches_workflows_without_losing_checked_files(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication
    from yeastprep.core.project import STAGE_DECONVOLVED, STAGE_DENOISED, STAGE_REDUCED, STAGE_TILES
    from yeastprep.core.project_scan import LeafInfo, StageScanResult, scan_project
    from yeastprep.ui import settings
    from yeastprep.ui.project_tree_panel import ProjectTreePanel
    from yeastprep.ui.selection_actions import actions_for_selection

    app = QApplication.instance() or QApplication([])
    stages_2d = (STAGE_REDUCED, STAGE_DENOISED, STAGE_DECONVOLVED)
    stages = (STAGE_RAW, STAGE_DIRECT, STAGE_VOLUME, *stages_2d, STAGE_TILES)
    raw = tmp_path / "field.tiff"
    raw.touch()
    for stage in (STAGE_DIRECT, *stages_2d):
        (tmp_path / stage).mkdir()
        (tmp_path / stage / raw.name).touch()

    tree = ProjectTreePanel()
    try:
        monkeypatch.setattr(settings, "add_recent_project_root", lambda _: None)
        monkeypatch.setattr(tree, "refresh", lambda: None)
        tree.raw_pattern_combo.setCurrentText("*.tiff")
        tree.set_project_root(str(tmp_path))
        snapshot = scan_project(str(tmp_path), "*.tiff", None, stages)
        snapshot.stages[STAGE_TILES] = StageScanResult(
            STAGE_TILES, exists=True, count=1,
            leaves=[LeafInfo("tile_fov", STAGE_TILES, "field", "field", "done")],
        )
        tree._apply_scan(snapshot)
        items = tree._stage_items

        def visible_stages():
            return {stage for stage, item in items.items() if not item.isHidden()}

        def choose(stage):
            tree.source_combo.setCurrentIndex(tree.source_combo.findData(stage))

        actions = []
        tree.file_selected.connect(lambda stage, path: actions.extend(actions_for_selection(stage, path, tree)))
        cleared = []
        tree.file_selection_cleared.connect(lambda: cleared.append(True))

        assert visible_stages() == {STAGE_RAW, STAGE_TILES, *stages_2d}
        reduced = items[STAGE_REDUCED].child(0)
        reduced.setCheckState(0, Qt.Unchecked)
        tree.tree.setCurrentItem(reduced)
        choose(STAGE_DIRECT)
        assert visible_stages() == {STAGE_RAW, STAGE_DIRECT, STAGE_TILES}
        assert tree.all_paths_for_stage(STAGE_REDUCED) == []
        assert cleared and tree.tree.currentItem() is None

        raw_item = items[STAGE_RAW].child(0)
        raw_item.setCheckState(0, Qt.Unchecked)
        tree.tree.setCurrentItem(raw_item)
        assert actions[-1].label == "Preview direct segmentation"
        choose(STAGE_VOLUME)
        assert actions[-1].label == "Set up 3D segmentation"
        assert visible_stages() == {STAGE_RAW, STAGE_TILES}
        assert tree.checked_paths_for_stage(STAGE_RAW) == []

        volume = tmp_path / STAGE_VOLUME
        volume.mkdir()
        (volume / raw.name).touch()
        volume_snapshot = scan_project(str(tmp_path), "*.tiff", STAGE_VOLUME, stages)
        volume_snapshot.stages[STAGE_TILES] = snapshot.stages[STAGE_TILES]
        tree._apply_scan(volume_snapshot)
        assert visible_stages() == {STAGE_RAW, STAGE_VOLUME, STAGE_TILES}
        assert tree.checked_paths_for_stage(STAGE_RAW) == []
        assert tree.checked_paths_for_stage(STAGE_VOLUME) == [str(volume / raw.name)]

        choose(STAGE_REDUCED)
        assert visible_stages() == {STAGE_RAW, STAGE_TILES, *stages_2d}
        assert tree.all_paths_for_stage(STAGE_REDUCED) == [str(tmp_path / STAGE_REDUCED / raw.name)]
        assert tree.checked_paths_for_stage(STAGE_REDUCED) == []
        assert actions[-1].label == "Reduce this file"
    finally:
        tree.shutdown()
        tree.close()
        app.processEvents()
