"""Tests for yeastprep.core.classify's pure filesystem-convention helpers
and its pooled-inference driver."""

import os

import numpy as np
import pytest
from tileclass.data.pooled_annotations import PooledAnnotations
from tileclass.tile_container import get_container, write_container

from yeastprep.core import classify
from yeastprep.core.classify import (
    ClassifyPoolResult,
    checkpoint_dir_for_project,
    classify_pool,
    default_supervised_checkpoint_paths,
    default_vicreg_checkpoint_paths,
    discover_fov_dirs,
    find_project_checkpoint,
)
from yeastprep.core.predictions import load_predictions


def test_discover_fov_dirs_lists_only_visible_containers(tmp_path):
    tiles_dir = tmp_path / "05_tiles"
    tiles_dir.mkdir(parents=True)
    (tiles_dir / "fov_001.tiles").write_bytes(b"")
    (tiles_dir / "fov_002.tiles").write_bytes(b"")
    (tiles_dir / ".hidden_fov.tiles").write_bytes(b"")
    (tiles_dir / "tile_index.csv").write_text("")

    assert discover_fov_dirs(tmp_path) == [
        tiles_dir / "fov_001.tiles",
        tiles_dir / "fov_002.tiles",
    ]


def test_discover_fov_dirs_missing_tiles_stage_returns_empty(tmp_path):
    assert discover_fov_dirs(tmp_path) == []


def test_checkpoint_dir_for_project_is_sibling_of_tiles_stage(tmp_path):
    assert checkpoint_dir_for_project(tmp_path) == tmp_path / "06_classifier"


def test_default_checkpoint_paths_are_distinct_per_kind(tmp_path):
    sup_weights, sup_meta = default_supervised_checkpoint_paths(tmp_path)
    vic_weights, vic_meta = default_vicreg_checkpoint_paths(tmp_path)

    checkpoint_dir = checkpoint_dir_for_project(tmp_path)
    assert checkpoint_dir in sup_weights.parents
    assert checkpoint_dir in vic_weights.parents
    assert sup_weights.parent != vic_weights.parent  # separate subfolders
    assert {sup_weights, sup_meta} != {vic_weights, vic_meta}


def test_find_project_checkpoint_none_when_not_yet_trained(tmp_path):
    assert find_project_checkpoint(tmp_path, "supervised") is None
    assert find_project_checkpoint(tmp_path, "vicreg") is None


def test_find_project_checkpoint_found_once_both_files_exist(tmp_path):
    weights_path, meta_path = default_supervised_checkpoint_paths(tmp_path)
    weights_path.parent.mkdir(parents=True)
    weights_path.write_bytes(b"fake weights")
    meta_path.write_text("{}")

    found = find_project_checkpoint(tmp_path, "supervised")
    assert found == (weights_path, meta_path)


def test_find_project_checkpoint_none_when_only_one_file_exists(tmp_path):
    weights_path, _meta_path = default_vicreg_checkpoint_paths(tmp_path)
    weights_path.parent.mkdir(parents=True)
    weights_path.write_bytes(b"fake weights")
    # meta.json not written yet

    assert find_project_checkpoint(tmp_path, "vicreg") is None


class _FakeClassifier:
    """Always predicts `label` with `confidence` -- enough to exercise
    `classify_pool`'s tagging/agreement bookkeeping without a real model."""

    categories = ["single", "junk"]

    def __init__(self, label="single", confidence=0.9):
        self.label = label
        self.confidence = confidence

    def predict(self, paths):
        return [(self.label, self.confidence) for _ in paths]


def _make_fov(tmp_path, n_tiles=4):
    tiles_dir = tmp_path / "proj1" / "05_tiles"
    tiles_dir.mkdir(parents=True)
    container = tiles_dir / "fov_001.tiles"
    cells = [
        (f"fov_001_cell{i:05d}", i, np.zeros((3, 4, 4), dtype=np.uint8)) for i in range(n_tiles)
    ]
    write_container(container, cells)
    return container


def test_classify_pool_replaces_predictions_but_never_human_tags(tmp_path):
    fov = _make_fov(tmp_path, n_tiles=4)
    sidecar = fov.parent / "fov_001.txt"
    sidecar.write_text(
        "#categories\tsingle\tjunk\n#dims\tCYX\n"
        "fov_001_cell00000\tjunk\n"  # human-confirmed
        "fov_001_cell00001\tjunk\t0.5\n"  # an older model's prediction
    )
    pooled = PooledAnnotations([str(fov)])

    result = classify_pool(pooled, _FakeClassifier(label="single", confidence=0.9))

    assert isinstance(result, ClassifyPoolResult)
    assert result.n_total == 4
    assert (result.n_newly_tagged, result.n_replaced) == (2, 1)
    tagged = dict((path, (category, confidence)) for path, category, confidence in pooled.tagged_items())
    assert tagged[f"{fov}/fov_001_cell00000"] == ("junk", None)  # untouched
    assert tagged[f"{fov}/fov_001_cell00001"] == ("single", 0.9)  # re-predicted
    assert tagged[f"{fov}/fov_001_cell00002"] == ("single", 0.9)  # newly tagged
    assert tagged[f"{fov}/fov_001_cell00003"] == ("single", 0.9)  # newly tagged
    predictions = load_predictions(get_container(fov))
    assert predictions.run_id
    assert predictions.by_cell == {
        f"fov_001_cell{i:05d}": ("single", 0.9) for i in range(4)
    }


def test_replaced_tiles_invalidate_saved_predictions(tmp_path):
    fov = _make_fov(tmp_path, n_tiles=1)
    classify_pool(PooledAnnotations([str(fov)]), _FakeClassifier())
    original = get_container(fov)
    # A re-export can keep the same cell ID while changing its crop.
    write_container(fov, [("fov_001_cell00000", 0, np.ones((3, 4, 4), dtype=np.uint8))])
    os.utime(fov, ns=(original.stamp[0], original.stamp[0] + 1_000_000_000))
    assert load_predictions(get_container(fov)) is None


def test_short_inference_batch_preserves_previous_run(tmp_path, monkeypatch):
    fov = _make_fov(tmp_path)
    pooled = PooledAnnotations([str(fov)])
    classifier = _FakeClassifier()
    classify_pool(pooled, classifier)
    previous = load_predictions(get_container(fov))
    monkeypatch.setattr(classifier, "predict", lambda _paths: [("junk", 0.5)])

    with pytest.raises(ValueError, match="wrong number of predictions"):
        classify_pool(pooled, classifier)

    assert load_predictions(get_container(fov)) == previous


def test_classify_pool_reports_progress_per_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(classify, "INFERENCE_CHUNK", 3)
    fov = _make_fov(tmp_path, n_tiles=4)
    progress = []

    classify_pool(
        PooledAnnotations([str(fov)]),
        _FakeClassifier(),
        progress_callback=lambda done, total: progress.append((done, total)),
    )

    assert progress == [(3, 4), (4, 4)]


def test_classify_pool_separates_tiles_the_model_trained_on(tmp_path):
    fov = _make_fov(tmp_path, n_tiles=3)
    (fov.parent / "fov_001.txt").write_text(
        "fov_001_cell00000\tsingle\n"
        "fov_001_cell00001\tsingle\n"
        "fov_001_cell00002\tjunk\n"
    )
    pooled = PooledAnnotations([str(fov)])
    classifier = _FakeClassifier(label="single")
    classifier.trained_on = {pooled.folders[0]: [0, 1]}  # cell labels

    result = classify_pool(pooled, classifier)

    assert (result.n_human_confirmed, result.n_agree_with_human) == (3, 2)
    assert (result.n_human_unseen, result.n_agree_unseen) == (1, 0)


def test_classify_pool_cannot_separate_for_a_model_trained_elsewhere(tmp_path):
    fov = _make_fov(tmp_path, n_tiles=1)
    (fov.parent / "fov_001.txt").write_text("fov_001_cell00000\tsingle\n")
    classifier = _FakeClassifier()
    classifier.trained_on = {"/some/other/machine/05_tiles/fov_001.tiles": [0]}

    result = classify_pool(PooledAnnotations([str(fov)]), classifier)

    assert result.n_human_unseen is None


def test_classify_pool_computes_agreement_with_human_confirmed(tmp_path):
    fov = _make_fov(tmp_path, n_tiles=2)
    sidecar = fov.parent / "fov_001.txt"
    sidecar.write_text(
        "#categories\tsingle\tjunk\n#dims\tCYX\n"
        "fov_001_cell00000\tsingle\n"
        "fov_001_cell00001\tjunk\n"
    )
    pooled = PooledAnnotations([str(fov)])

    # Predicts "single" for everything -- agrees with cell00000, disagrees with cell00001.
    result = classify_pool(pooled, _FakeClassifier(label="single", confidence=1.0))

    assert result.n_human_confirmed == 2
    assert result.n_agree_with_human == 1
    assert result.accuracy_vs_human == 0.5
    assert result.n_newly_tagged == 0  # both tiles were already tagged


def test_classify_pool_empty_pool(tmp_path):
    fov = _make_fov(tmp_path, n_tiles=0)
    pooled = PooledAnnotations([str(fov)])

    result = classify_pool(pooled, _FakeClassifier())

    assert result.n_total == 0
    assert result.mean_confidence is None
    assert result.accuracy_vs_human is None
