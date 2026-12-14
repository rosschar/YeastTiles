"""Save model predictions independently of the editable annotation sidecar."""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from tileclass.tile_container import get_container


@dataclass(frozen=True)
class Predictions:
    run_id: str
    by_cell: dict[str, tuple[str, float]]


def prediction_path(fov_path) -> Path:
    return Path(fov_path).with_suffix(".predictions.json")


def save_predictions(container, predictions: Predictions) -> None:
    if predictions.by_cell.keys() != container.entries.keys():
        raise ValueError(f"Incomplete model predictions for {container.path}")
    if get_container(container.path).stamp != container.stamp:
        raise ValueError(f"Tiles changed during inference for {container.path}")

    path = prediction_path(container.path)
    record = {
        "version": 1,
        "tile_stamp": list(container.stamp),
        "run_id": predictions.run_id,
        "predictions": predictions.by_cell,
    }
    with TemporaryDirectory(prefix=".predictions-", dir=path.parent) as temporary:
        pending = Path(temporary) / path.name
        pending.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        pending.replace(path)


def load_predictions(container) -> Predictions | None:
    """Load a complete run for this revision of the FOV, if available."""
    try:
        text = prediction_path(container.path).read_text(encoding="utf-8")
        record = json.loads(text)
        if record["version"] != 1 or record["tile_stamp"] != list(container.stamp):
            return None
        run_id = record["run_id"]
        rows = record["predictions"]
        if not isinstance(run_id, str) or not run_id or rows.keys() != container.entries.keys():
            return None
        predictions = {}
        for cell_id, (category, confidence) in rows.items():
            if (
                not isinstance(category, str)
                or not category
                or not isinstance(confidence, (float, int))
                or not 0 <= confidence <= 1
            ):
                return None
            predictions[cell_id] = (category, confidence)
        return Predictions(run_id, predictions)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def cell_labels(store, cell_id, predictions: Predictions | None):
    """Return the current category, its confidence, and the AI prediction."""
    category = store.get(cell_id)
    confidence = store.confidence(cell_id)
    if predictions is not None:
        return category, confidence, predictions.by_cell[cell_id]
    return category, confidence, (category, confidence) if category and confidence is not None else None
