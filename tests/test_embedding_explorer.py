"""The Classify Tiles page's embedding explorer, run headless: lasso ->
grid -> tag -> saved to the sidecar and recolored on the plot."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QPoint  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402
from tileclass.data.pooled_annotations import PooledAnnotations  # noqa: E402
from tileclass.main_window import MainWindow  # noqa: E402
from tileclass.tile_container import write_container  # noqa: E402

from yeastprep.ui.diagnostics.embedding_explorer import EmbeddingExplorerWidget  # noqa: E402
from yeastprep.ui.diagnostics.embedding_scatter_widget import UNLABELED_LABEL  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _crop(seed, size=32):
    rng = np.random.default_rng(seed)
    bf = rng.integers(0, 255, size=(size, size), dtype=np.uint8)
    target = rng.integers(0, 255, size=(size, size), dtype=np.uint8)
    mask = np.full((size, size), 255, dtype=np.uint8)
    return np.stack([bf, target, mask], axis=0)


@pytest.fixture
def explorer_setup(qapp, tmp_path):
    container = tmp_path / "fov.tiles"
    cells = [(f"fov_cell{i:05d}", i, _crop(i)) for i in range(6)]
    write_container(container, cells)
    paths = [os.path.normpath(str(container / cell_id)) for cell_id, _, _ in cells]

    pooled = PooledAnnotations([container])
    pooled.add_category("single")
    pooled.add_category("budding")
    pooled.update([(paths[5], "single")])

    labels = [UNLABELED_LABEL] * 5 + ["single"]
    xy = np.random.default_rng(0).normal(size=(6, 2))

    explorer = EmbeddingExplorerWidget()
    explorer.show_embedding(xy, labels, paths, pooled)
    yield explorer, paths, container
    explorer.shutdown()


def test_lasso_fills_grid_with_unlabeled_first_all_selected(explorer_setup):
    explorer, paths, _ = explorer_setup
    explorer._on_lasso([5, 0, 1])
    assert explorer.grid.paths == [paths[0], paths[1], paths[5]]
    assert explorer.grid.selected_paths == explorer.grid.paths


def test_viewer_display_persists_and_umap_renders_same_composite(explorer_setup):
    explorer, paths, container = explorer_setup
    viewer = MainWindow([container], paths)
    viewer.channel_state.resize(3)
    viewer.channel_state.set(0, color_hex="#d03080", opacity=0.6, blend_mode="overlay", clim=(40, 140))
    viewer.channel_state.set(1, visible=False)
    viewer.channel_state.set(2, visible=False)
    expected = viewer.thumbnail_grid.rgb_for(paths[0])
    viewer.close()

    reopened = MainWindow([container], paths)
    reopened.max_C = 3
    reopened._update_channel_state()
    try:
        assert reopened.channel_state[0].clim == (40, 140)
        assert reopened.channel_state[1].visible is False
        np.testing.assert_array_equal(reopened.thumbnail_grid.rgb_for(paths[0]), expected)
        explorer._on_lasso([0])
        np.testing.assert_array_equal(explorer.grid.rgb_for(paths[0]), expected)
    finally:
        reopened.close()


def test_blackout_toggle_matches_umap_and_viewer(tmp_path, qapp):
    folder = tmp_path / "05_tiles"
    folder.mkdir()
    container = folder / "field.tiles"
    crop = _crop(9)
    crop[2, :5] = 0
    cell = "field_cell00001"
    write_container(container, [(cell, 1, crop)], metadata={"field_shape": list(crop.shape[-2:])})
    path = str(container / cell)
    pooled = PooledAnnotations([container])
    explorer = EmbeddingExplorerWidget()
    explorer.show_embedding(np.zeros((1, 2)), [UNLABELED_LABEL], [path], pooled)
    viewer = MainWindow([container], [path])
    try:
        full = viewer.thumbnail_grid.rgb_for(path)
        assert full[:5].any()
        viewer.set_mask_blackout(True)
        masked = viewer.thumbnail_grid.rgb_for(path)
        assert not masked[:5].any()
        np.testing.assert_array_equal(full[5:], masked[5:])
        explorer._on_lasso([0])
        assert explorer.blackout.isChecked()
        np.testing.assert_array_equal(explorer.grid.rgb_for(path), masked)
        explorer.blackout.setChecked(False)
        np.testing.assert_array_equal(explorer.grid.rgb_for(path), full)
        assert not PooledAnnotations([container]).blackout_for(path)
    finally:
        explorer.shutdown()
        viewer.close()


def test_repeated_lasso_item_only_appears_once(explorer_setup):
    explorer, paths, _ = explorer_setup
    explorer._on_lasso([0, 1, 0, 1])
    assert explorer.grid.paths == paths[:2]
    assert explorer.grid.selected_paths == paths[:2]


def test_number_key_tags_selection_saves_and_recolors(explorer_setup):
    explorer, paths, container = explorer_setup
    explorer._on_lasso([0, 1, 2])
    explorer.assign_number(2)  # "budding"

    fresh = PooledAnnotations([container])  # re-read from disk
    assert [fresh.get(p) for p in paths[:3]] == ["budding"] * 3
    assert all(fresh.confidence(p) is None for p in paths[:3])  # human-set
    assert explorer.labels_for(paths) == ["budding"] * 3 + [UNLABELED_LABEL] * 2 + ["single"]

    # Labeled points are drawn last (on top): 2 unlabeled, then 4 labeled.
    sizes = explorer.scatter._points.get_sizes()
    assert list(sizes[:2]) == [5, 5] and all(sizes[2:] == 16)


def test_deselected_tiles_are_left_alone(explorer_setup):
    explorer, paths, container = explorer_setup
    explorer._on_lasso([0, 1, 2])
    explorer.grid._select(paths[1], ctrl_or_cmd=True, shift=False)  # Ctrl-click off
    explorer.assign_category("single")

    fresh = PooledAnnotations([container])
    assert [fresh.get(p) for p in paths[:3]] == ["single", None, "single"]
    # The plot rings exactly the grid selection.
    assert len(explorer.scatter._highlight.get_offsets()) == 2


def test_clear_tag(explorer_setup):
    explorer, paths, container = explorer_setup
    explorer._on_lasso([5])
    explorer.assign_category("")
    assert PooledAnnotations([container]).get(paths[5]) is None
    assert explorer.labels_for([paths[5]]) == [UNLABELED_LABEL]


def test_hover_preview_shows_and_hides(explorer_setup):
    explorer, _, _ = explorer_setup
    explorer._on_point_hovered(3, QPoint(10, 10))
    assert explorer.preview.isVisible()
    assert "fov" in explorer.preview.caption.text()
    explorer._on_point_hovered(-1, QPoint(0, 0))
    assert not explorer.preview.isVisible()


def test_scatter_lasso_reports_indices_inside(explorer_setup):
    explorer, _, _ = explorer_setup
    got = []
    explorer.scatter.lassoSelected.connect(got.append)
    xy = explorer.scatter._xy
    lo, hi = xy.min(axis=0) - 1, xy.max(axis=0) + 1
    explorer.scatter._on_lasso([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])])
    assert got == [list(range(6))]


def test_refresh_picks_up_tags_written_elsewhere(explorer_setup):
    explorer, paths, container = explorer_setup
    explorer._on_lasso([0, 1, 5])

    # A tile viewer opened on these tiles tags two and clears the third.
    viewer = PooledAnnotations([container])
    viewer.update([(paths[0], "budding"), (paths[1], "single"), (paths[5], "")])
    viewer.update_with_confidence([(paths[2], "single", 0.8)])  # AI guess: not "labeled"
    assert explorer.labels_for(paths)[0] == UNLABELED_LABEL  # not yet seen

    explorer.refresh_from_disk()

    assert explorer.labels_for(paths) == [
        "budding", "single", UNLABELED_LABEL, UNLABELED_LABEL, UNLABELED_LABEL, UNLABELED_LABEL
    ]
    assert explorer.grid.paths == [paths[0], paths[1], paths[5]]  # grid unchanged
    sizes = explorer.scatter._points.get_sizes()
    assert list(sizes[:4]) == [5] * 4 and all(sizes[4:] == 16)
