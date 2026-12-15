"""End-to-end test of tileclass.training.supervised.train_classifier on
tiny synthetic crops -- exercises the real training loop (no mocking,
matching this project's convention) at a scale that runs in a few seconds
on CPU: 1 epoch per stage, ~20 crops across 2 categories.
"""

import json
from dataclasses import replace

import numpy as np
import pytest
import tifffile

pytest.importorskip("torch")

from tileclass.tile_container import write_container
from tileclass.training.supervised import (
    TrainingCancelled,
    TrainingParams,
    resolve_target_categories,
    train_classifier,
)


def _synthetic_crop(seed, size=64):
    rng = np.random.default_rng(seed)
    brightfield = rng.integers(0, 255, size=(size, size), dtype=np.uint8)
    target = rng.integers(0, 255, size=(size, size), dtype=np.uint8)
    mask = np.full((size, size), 255, dtype=np.uint8)
    return np.stack([brightfield, target, mask], axis=0)


def _write_synthetic_crop(path, seed, size=64):
    tifffile.imwrite(
        path, _synthetic_crop(seed, size), photometric="minisblack", metadata={"axes": "CYX"}
    )


def _make_records(tmp_path, n_per_class=6, *, with_markers=False):
    """Packs every crop into one `fov.tiles` container (matching real
    usage -- see tile_container.py's module docstring) rather than one
    loose tif per crop, so records here exercise the same container-ref
    path format `_save_weights`'s `trained_on` provenance expects."""
    container_path = tmp_path / "fov.tiles"
    records = []
    cells = []
    seed = 0
    for label in ("single", "junk"):
        for i in range(n_per_class):
            cell_id = f"fov_cell{seed:05d}"
            crop = _synthetic_crop(seed)
            if with_markers:
                crop = np.concatenate((crop, np.roll(crop[:2], 1, axis=-1)))
            cells.append((cell_id, seed, crop))
            records.append((str(container_path / cell_id), label))
            seed += 1
    metadata = {"marker_channels": [1, 2]} if with_markers else None
    write_container(container_path, cells, metadata=metadata)
    return records


def _tiny_params():
    return TrainingParams(
        val_frac=0.3,
        batch_size=4,
        probe_epochs=1,
        finetune_epochs=1,
    )


def test_resolve_target_categories_returns_sorted_record_labels():
    records = [("a.tif", "single"), ("b.tif", "junk"), ("c.tif", "single")]
    assert resolve_target_categories(records) == ["junk", "single"]


def test_train_and_predict_with_selected_markers(tmp_path, monkeypatch):
    import torch

    from tileclass.classifiers.yeast_efficientnet import YeastEfficientNetClassifier
    from tileclass.training.model import build_yeast_efficientnet

    channels = ("green", "magenta")
    records = _make_records(tmp_path, with_markers=True)
    backbone_path = tmp_path / "backbone.pth"
    params = replace(_tiny_params(), input_channels=channels)
    torch.save(build_yeast_efficientnet(None, pretrained=False, input_channels=channels).state_dict(),
               backbone_path)
    output = tmp_path / "trained"
    with pytest.raises(ValueError, match="starting backbone expects Brightfield, Original target"):
        train_classifier(records, params=params, backbone_weights_path=backbone_path, output_dir=output)
    assert not output.exists()
    backbone_path.with_name("meta.json").write_text(json.dumps({"input_channels": list(channels)}))

    result = train_classifier(records, params=params, backbone_weights_path=backbone_path, output_dir=output)
    meta = json.loads(result.weights_path.with_name("meta.json").read_text())
    assert meta["input_channels"] == list(channels)
    monkeypatch.setattr("tileclass.classifiers.yeast_efficientnet.select_device", lambda: torch.device("cpu"))
    classifier = YeastEfficientNetClassifier(result.weights_path, result.weights_path.with_name("meta.json"))
    assert classifier.input_channels == channels
    assert len(classifier.predict([records[0][0]])) == 1


def test_train_classifier_runs_and_saves_weights(tmp_path, monkeypatch):
    weights_dir = tmp_path / "weights"
    weights_path = weights_dir / "weights.pth"
    meta_path = weights_dir / "meta.json"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", weights_path)

    records = _make_records(tmp_path)
    progress_events = []

    result = train_classifier(
        records, params=_tiny_params(), progress_callback=progress_events.append
    )

    assert weights_path.exists()
    assert meta_path.exists()
    assert set(result.categories) == {"single", "junk"}
    assert result.train_count > 0
    assert result.val_count > 0
    assert 0.0 <= result.val_accuracy <= 1.0
    assert set(result.per_class_accuracy) == set(result.categories)
    assert sum(result.per_class_val_count.values()) == result.val_count
    # probe (1 epoch) + finetune (1 epoch)
    assert len(progress_events) == 2
    assert {e.stage for e in progress_events} == {"probe", "finetune"}


def test_train_classifier_backs_up_existing_weights_on_rerun(tmp_path, monkeypatch):
    """Every run trains from scratch (no warm start -- see module
    docstring), but a rerun that lands in the same live slot should still
    back up whatever was there before overwriting it."""
    weights_dir = tmp_path / "weights"
    weights_path = weights_dir / "weights.pth"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", weights_path)

    records = _make_records(tmp_path)

    train_classifier(records, params=_tiny_params())
    assert weights_path.exists()
    assert not list(weights_dir.glob("weights.pth.bak-*"))

    # A second run should back up the first run's weights before overwriting.
    train_classifier(records, params=_tiny_params())
    backups = list(weights_dir.glob("weights.pth.bak-*"))
    assert len(backups) == 1


def test_train_classifier_records_trained_on_paths(tmp_path, monkeypatch):
    weights_dir = tmp_path / "weights"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", weights_dir / "weights.pth")

    records = _make_records(tmp_path)
    result = train_classifier(records, params=_tiny_params())

    meta = json.loads((weights_dir / "meta.json").read_text())
    # Grouped by container path -> sorted cell labels -- see
    # tile_container.group_training_provenance.
    # The score "Deploy" is decided on stays with the checkpoint.
    assert meta["validation"] == {"accuracy": result.val_accuracy, "n": result.val_count}
    trained_on = meta["trained_on"]
    assert set(trained_on) == {str(tmp_path / "fov.tiles")}
    trained_labels = trained_on[str(tmp_path / "fov.tiles")]
    assert trained_labels
    assert len(trained_labels) == result.train_count


def test_train_classifier_warm_starts_from_vicreg_backbone(tmp_path, monkeypatch):
    import torch

    from tileclass.training.model import build_yeast_efficientnet

    weights_dir = tmp_path / "weights"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", weights_dir / "weights.pth")

    backbone_path = tmp_path / "vicreg_backbone.pth"
    headless_backbone = build_yeast_efficientnet(num_classes=None, pretrained=False)
    torch.save(headless_backbone.state_dict(), backbone_path)

    records = _make_records(tmp_path)
    result = train_classifier(
        records, params=_tiny_params(), backbone_weights_path=backbone_path
    )

    assert result.train_count > 0
    assert (weights_dir / "weights.pth").exists()


def test_train_classifier_rejects_mismatched_backbone(tmp_path, monkeypatch):
    weights_dir = tmp_path / "weights"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", weights_dir / "weights.pth")

    import torch

    bogus_path = tmp_path / "bogus_backbone.pth"
    torch.save({"not": "a real state dict"}, bogus_path)

    records = _make_records(tmp_path)
    with pytest.raises(ValueError, match="doesn't match"):
        train_classifier(records, params=_tiny_params(), backbone_weights_path=bogus_path)


def test_train_classifier_rejects_unrecognized_category(tmp_path, monkeypatch):
    """With an explicit `categories` override narrower than what's in
    `records` -- the only way an "unrecognized category" can arise now
    that vocabulary is never inferred from a deployed classifier (see
    module docstring)."""
    weights_dir = tmp_path / "weights"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", weights_dir / "weights.pth")

    records = _make_records(tmp_path)
    records.append((str(tmp_path / "mystery.tif"), "not_a_real_category"))
    _write_synthetic_crop(tmp_path / "mystery.tif", seed=999)

    with pytest.raises(ValueError, match="not_a_real_category"):
        train_classifier(
            records, params=_tiny_params(), categories=["single", "junk"]
        )


def test_train_classifier_rejects_too_little_data(tmp_path, monkeypatch):
    weights_dir = tmp_path / "weights"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", weights_dir / "weights.pth")

    path = tmp_path / "only_one.tif"
    _write_synthetic_crop(path, seed=0)

    with pytest.raises(ValueError):
        train_classifier([(str(path), "single")], params=_tiny_params())


def test_train_classifier_output_dir_does_not_touch_live_slot(tmp_path, monkeypatch):
    live_dir = tmp_path / "live_weights"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", live_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", live_dir / "weights.pth")

    session_dir = tmp_path / "session_output"
    records = _make_records(tmp_path)

    result = train_classifier(records, params=_tiny_params(), output_dir=session_dir)

    assert (session_dir / "weights.pth").exists()
    assert (session_dir / "meta.json").exists()
    assert result.weights_path == session_dir / "weights.pth"
    assert not live_dir.exists()  # yeastprep-driven runs never touch the live slot


def test_train_classifier_honors_cancel_check(tmp_path, monkeypatch):
    weights_dir = tmp_path / "weights"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", weights_dir / "weights.pth")

    records = _make_records(tmp_path)

    with pytest.raises(TrainingCancelled):
        train_classifier(
            records,
            params=_tiny_params(),
            cancel_check=lambda: True,
        )
    assert not (weights_dir / "weights.pth").exists()


def test_train_classifier_cancel_after_progress_saves_best_weights(tmp_path, monkeypatch):
    """Cancelling after at least one epoch has finished shouldn't discard
    the run -- it should save the best epoch reached so far, same as a
    completed run, and flag the result as cancelled."""
    weights_dir = tmp_path / "weights"
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr("tileclass.training.supervised.WEIGHTS_PATH", weights_dir / "weights.pth")

    records = _make_records(tmp_path)

    # Cancel partway through the finetune stage (probe_epochs=2 finishes
    # uninterrupted; finetune's cancel_check flips true on its 2nd check).
    calls = {"n": 0}

    def cancel_after_a_few():
        calls["n"] += 1
        return calls["n"] > 3

    result = train_classifier(
        records,
        params=TrainingParams(val_frac=0.3, batch_size=4, probe_epochs=2, finetune_epochs=5),
        cancel_check=cancel_after_a_few,
    )

    assert result.cancelled is True
    assert (weights_dir / "weights.pth").exists()
    assert (weights_dir / "meta.json").exists()
    assert 0.0 <= result.val_accuracy <= 1.0
