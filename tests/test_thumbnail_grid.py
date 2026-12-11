"""Viewport-driven loading, including cache misses and read failures."""

import os
from collections import Counter
from time import monotonic

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication, QScrollArea  # noqa: E402

from tileclass.data import thumbnail_cache  # noqa: E402
from tileclass.widgets.thumbnail_grid import ThumbnailGridWidget  # noqa: E402

PLANE = np.arange(64, dtype=np.uint8).reshape(1, 8, 8)


@pytest.fixture
def viewer():
    app = QApplication.instance() or QApplication([])
    scroll = QScrollArea()
    grid = ThumbnailGridWidget(cache_bytes=PLANE.nbytes * 4)
    grid.set_tile_size(64)
    grid.set_show_info(False)
    scroll.resize(105, 94)
    scroll.setWidgetResizable(True)
    scroll.setWidget(grid)
    yield scroll, grid
    grid.close()
    scroll.close()
    app.processEvents()


def wait_for(condition):
    deadline = monotonic() + 5
    while not condition() and monotonic() < deadline:
        QTest.qWait(10)
    assert condition()


def test_background_decode_retries_a_failed_read(viewer, monkeypatch):
    scroll, grid = viewer
    attempts = Counter()

    def load(path):
        attempts[path] += 1
        if attempts[path] == 1:
            raise OSError("temporary short read")
        return PLANE

    monkeypatch.setattr(thumbnail_cache, "load_plane", load)
    grid.set_items(["tile", "tile"])
    scroll.show()

    wait_for(lambda: "tile" in grid._pixmap_cache)
    assert attempts["tile"] == 2
    assert grid.paths == ["tile"]


def test_scrolling_loads_new_tiles_and_recovers_evicted_tiles(viewer, monkeypatch):
    scroll, grid = viewer
    attempts = Counter()

    def load(path):
        attempts[path] += 1
        return PLANE

    monkeypatch.setattr(thumbnail_cache, "load_plane", load)
    paths = [f"tile_{i}" for i in range(20)]
    grid.set_items(paths)
    scroll.show()
    wait_for(lambda: paths[0] in grid._pixmap_cache)
    assert paths[-1] not in attempts

    bar = scroll.verticalScrollBar()
    for index in (5, 10, 19):
        bar.setValue(grid._cell_rect(index).top())
        wait_for(lambda: paths[index] in grid._pixmap_cache)

    assert paths[0] not in grid._cache
    bar.setValue(0)
    wait_for(lambda: paths[0] in grid._pixmap_cache)
    assert attempts[paths[0]] == 2


def test_failed_tile_can_recover_through_the_hover_preview(viewer, monkeypatch):
    scroll, grid = viewer
    allow_read = False

    def load(path):
        if not allow_read:
            raise OSError("tile could not be read")
        return PLANE

    monkeypatch.setattr(thumbnail_cache, "load_plane", load)
    grid.set_items(["tile"])
    scroll.show()
    wait_for(lambda: grid._decode_errors.get("tile") == "tile could not be read")

    allow_read = True
    assert grid.rgb_for("tile").max() > 0
    wait_for(lambda: "tile" in grid._pixmap_cache)
    assert "tile" not in grid._decode_errors
