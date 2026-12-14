"""The Classify Tiles page's Results tab: per-FOV category counts, the two
CSV files it saves, and the inference run that feeds them."""

import csv
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QSettings  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402
from tileclass.data.annotations import TileAnnotations  # noqa: E402
from tileclass.tile_container import write_container  # noqa: E402

from yeastprep.core.classify import classify_pool  # noqa: E402
from yeastprep.ui import settings  # noqa: E402
from yeastprep.ui.classification_counts import timepoint_hours, write_count_csv  # noqa: E402
from yeastprep.ui.classifier_pool import ClassifierPool  # noqa: E402
from yeastprep.ui.diagnostics.annotation_analytics_panel import AnnotationAnalyticsPanel  # noqa: E402
from yeastprep.ui.diagnostics.classification_results_panel import (  # noqa: E402
    results_table,
    write_summary_csv,
    write_tile_csv,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def scope(qapp, tmp_path, monkeypatch):
    path = str(tmp_path / "settings.ini")
    monkeypatch.setattr(settings, "_settings", lambda: QSettings(path, QSettings.IniFormat))
    tiles = tmp_path / "project" / "05_tiles"
    tiles.mkdir(parents=True)
    crop = np.zeros((3, 8, 8), dtype=np.uint8)
    for fov, n in (("a_0hr_f01", 4), ("b_12hr_f01", 2)):
        write_container(tiles / f"{fov}.tiles", [(f"{fov}_cell{i:05d}", i, crop) for i in range(n)])
    store = TileAnnotations(str(tiles / "a_0hr_f01.tiles"))
    store.add_category("single")
    store.add_category("tetrad")
    store.update([("a_0hr_f01_cell00000", "single")])
    store.update_with_confidence([
        ("a_0hr_f01_cell00001", "tetrad", 0.8), ("a_0hr_f01_cell00002", "single", 0.6),
    ])

    pool = ClassifierPool()
    pool.add_project(str(tmp_path / "project"))
    return pool.scope("classify")


def _read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.reader(f))


def test_results_table_counts_tags_per_fov(scope, tmp_path):
    table = results_table(scope.snapshot())

    assert table.header() == ["project", "fov", "tiles", "single", "tetrad", "unclassified", "human_set"]
    assert table.rows == [
        ["project", "a_0hr_f01", 4, 2, 1, 1, 1], ["project", "b_12hr_f01", 2, 0, 0, 2, 0],
    ]
    assert table.total() == ["", "All 2 FOV(s)", 6, 2, 1, 3, 1]

    write_summary_csv(tmp_path / "summary.csv", table)
    assert _read(tmp_path / "summary.csv") == [
        table.header(),
        ["project", "a_0hr_f01", "4", "2", "1", "1", "1"],
        ["project", "b_12hr_f01", "2", "0", "0", "2", "0"],
    ]


def test_tile_csv_has_one_row_per_cell(scope, tmp_path):
    n = write_tile_csv(tmp_path / "tiles.csv", scope.checked_fov_dirs())

    rows = _read(tmp_path / "tiles.csv")
    assert n == 6 and len(rows) == 7
    assert rows[0] == [
        "project", "fov", "cell", "category", "source", "confidence", "timepoint_hours",
        "human_reviewed_category", "ai_category", "ai_confidence", "ai_prediction_run",
    ]
    assert rows[1] == ["project", "a_0hr_f01", "0", "single", "human", "", "0.0", "single", "", "", ""]
    assert rows[2] == ["project", "a_0hr_f01", "1", "tetrad", "ai", "0.8000", "0.0", "", "tetrad", "0.8", ""]
    assert rows[4] == ["project", "a_0hr_f01", "3", "", "", "", "0.0", "", "", "", ""]


@pytest.mark.parametrize(
    ("name", "hours"),
    [
        ("wt_0hr_field01.tiles", 0),
        ("wt_2hr_field01.tiles", 2),
        ("wt_12hr_field01.tiles", 12),
        ("wt_24hr_field01.tiles", 24),
        ("wt_0.5HR_field01.tiles", 0.5),
        ("wt_a12hr_field01.tiles", None),
        ("wt_12hrs_field01.tiles", None),
        ("wt_0hr_2hr_field01.tiles", None),
    ],
)
def test_timepoint_uses_filename_tokens(name, hours):
    assert timepoint_hours(name) == hours


class TetradClassifier:
    def predict(self, paths):
        return [("tetrad", 0.9) for _ in paths]


def test_count_exports_keep_ai_and_human_labels_for_the_same_cell(scope, tmp_path):
    snapshot = scope.snapshot()
    fov_dirs = snapshot.checked_fov_dirs()
    assert snapshot.fov_tallies()[0][1].ai_counts == {"single": 1, "tetrad": 1}
    classify_pool(snapshot.pooled_annotations(), TetradClassifier())
    tallies = snapshot.fov_tallies()
    write_count_csv(tmp_path / "counts.csv", tallies)
    header, *rows = _read(tmp_path / "counts.csv")
    data = {(row[1], row[3], row[4]): dict(zip(header, row)) for row in rows}

    fov = "a_0hr_f01"
    assert data[fov, "human_reviewed", "single"]["count"] == "1"
    assert data[fov, "ai", "tetrad"]["count"] == "4"
    assert data[fov, "ai_paired", "tetrad"]["count"] == "1"
    assert data[fov, "human_reviewed_paired", "tetrad"]["percentage"] == "0.0"
    assert data[fov, "ai_paired", "tetrad"]["source_total"] == "1"
    assert data["b_12hr_f01", "human_reviewed", "single"]["percentage"] == ""
    assert data["b_12hr_f01", "ai", "tetrad"]["timepoint_hours"] == "12.0"
    run = data[fov, "ai", "tetrad"]["ai_prediction_run"]
    assert run and run == data["b_12hr_f01", "ai", "tetrad"]["ai_prediction_run"]

    write_tile_csv(tmp_path / "tiles.csv", fov_dirs)
    header, reviewed, *_ = _read(tmp_path / "tiles.csv")
    tile = dict(zip(header, reviewed))
    assert tile["human_reviewed_category"] == "single"
    assert tile["ai_category"] == "tetrad"
    assert tile["ai_confidence"] == "0.9"
    assert tile["ai_prediction_run"] == run


def test_plot_automatically_maps_time_and_keeps_unselected_categories_in_denominator(qapp, scope):
    panel = AnnotationAnalyticsPanel(scope)
    panel.show()
    try:
        assert _wait(qapp, lambda: panel.save_figure_btn.isEnabled())
        panel._category_checkboxes["tetrad"].setChecked(False)
        ai_line = panel.figure.axes[1].lines[1]
        assert list(ai_line.get_xdata()) == [0, 12]
        assert ai_line.get_ydata()[0] == 50.0
        assert np.isnan(ai_line.get_ydata()[1])

        classify_pool(scope.pooled_annotations(), TetradClassifier())
        panel.refresh_from_pool()
        assert _wait(qapp, lambda: panel._tallies[0][1].prediction_run)
        panel._category_checkboxes["tetrad"].setChecked(True)
        assert panel.figure.axes[0].get_ylim()[1] >= 4
        panel.paired_only_cb.setChecked(True)
        counts = {line.get_label(): line.get_ydata()[0] for line in panel.figure.axes[0].lines}
        assert counts == {
            "single · Human-reviewed": 1, "single · AI": 0,
            "tetrad · Human-reviewed": 0, "tetrad · AI": 1,
        }
        panel.fov_table.item(0, 3).setText("2")
        assert list(panel.figure.axes[0].lines[0].get_xdata()) == [2, 12]
    finally:
        panel.shutdown()
        panel.close()


def _wait(qapp, cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end and not cond():
        qapp.processEvents()
        time.sleep(0.005)
    return cond()


def test_page_runs_inference_and_fills_the_results_tab(qapp, scope, tmp_path, monkeypatch):
    from yeastprep.ui.pages import classify_tiles_page
    from yeastprep.ui.pages.classify_tiles_page import ClassifyTilesPage

    class FakeClassifier:
        def __init__(self, weights_path=None, meta_path=None):
            pass

        def predict(self, paths):
            return [("tetrad", 0.9) for _ in paths]

    monkeypatch.setattr(classify_tiles_page, "YeastEfficientNetClassifier", FakeClassifier)
    page = ClassifyTilesPage(scope)
    monkeypatch.setattr(page.infer_picker, "weights_path", lambda: tmp_path / "weights.pth")
    page.show()
    page.right_tabs.setCurrentIndex(page._results_tab_index)
    try:
        page._run_inference()
        assert _wait(qapp, lambda: page._inference_thread is None)
        # 3 blank tiles filled, the 2 earlier predictions replaced.
        assert "3 newly tagged, 2 earlier prediction(s) replaced" in page.inference_log.toPlainText()
        assert not page.inference_progress.isVisible()

        panel = page.results_panel
        assert _wait(qapp, lambda: panel._data.rows and panel._data.total()[4] == 5)
        assert panel.table.rowCount() == 3  # two FOVs + the total
        assert panel.table.item(2, 4).text() == "5"  # tetrad, all FOVs
    finally:
        page.shutdown()
        page.close()
