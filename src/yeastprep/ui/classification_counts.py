"""Per-source classification counts for CSV export and time-course plots."""

import csv
import math
import re
from collections import Counter
from pathlib import Path

HUMAN = "human_reviewed"
AI = "ai"
PAIRED_HUMAN = "human_reviewed_paired"
PAIRED_AI = "ai_paired"

_HOUR_TOKEN = re.compile(r"(?:^|_)([0-9]+(?:\.[0-9]+)?)hr(?=_|$)", re.IGNORECASE)


def timepoint_hours(fov_path) -> float | None:
    matches = _HOUR_TOKEN.findall(Path(fov_path).stem)
    if len(matches) == 1:
        value = float(matches[0])
        if math.isfinite(value):
            return value
    return None


def counts_by_source(tally):
    return {
        HUMAN: tally.human_counts,
        AI: tally.ai_counts,
        PAIRED_HUMAN: tally.paired_human_counts,
        PAIRED_AI: tally.paired_ai_counts,
    }


def count_categories(tallies):
    categories = {}
    for _path, tally in tallies:
        for name in [*tally.vocabulary, *sorted(tally.counts), *sorted(tally.ai_counts)]:
            categories.setdefault(name, None)
    return list(categories)


def group_by_time(tallies, timepoints, sources):
    """Pool counts by time and source; count all categories before filtering the plot."""
    by_time = {}
    for path, tally in tallies:
        hours = timepoints.get(path)
        if hours is None:
            continue
        group = by_time.setdefault(hours, {source: Counter() for source in sources})
        for source, counts in counts_by_source(tally).items():
            if source in group:
                group[source].update(counts)
    return dict(sorted(by_time.items()))


def write_count_csv(path, tallies, timepoints=None):
    """One row per FOV, source and category, with source-specific denominators."""
    categories = count_categories(tallies)
    with open(path, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow([
            "project", "fov", "timepoint_hours", "source", "category", "count",
            "source_total", "percentage", "fov_tiles", "ai_prediction_run",
        ])
        for fov_path, tally in tallies:
            fov = Path(fov_path)
            hours = timepoint_hours(fov) if timepoints is None else timepoints.get(fov_path)
            for source, counts in counts_by_source(tally).items():
                total = sum(counts.values())
                for category in categories:
                    count = counts.get(category, 0)
                    writer.writerow([
                        fov.parent.parent.name, fov.stem, hours, source, category, count, total,
                        100 * count / total if total else None, tally.n_tiles, tally.prediction_run,
                    ])
