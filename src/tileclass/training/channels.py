"""Channel roles shared by exported tiles, model inputs, and checkpoints."""

import json
from pathlib import Path

from ..tile_container import container_and_cell, get_container

DEFAULT_INPUT_CHANNELS = ("brightfield", "target")
CHANNEL_LABELS = {
    "brightfield": "Brightfield",
    "target": "Original target",
    "green": "Green marker",
    "magenta": "Magenta marker",
}
CHANNEL_PLANES = {"brightfield": 0, "target": 1, "green": 3, "magenta": 4}
MASK_PLANE = 2


def input_channel_names(channels):
    """Validate the ordered intensity channels. The segmentation mask is separate."""
    if (
        not isinstance(channels, (tuple, list))
        or not channels
        or any(not isinstance(channel, str) or channel not in CHANNEL_PLANES for channel in channels)
        or len(set(channels)) != len(channels)
    ):
        raise ValueError("Select one or more different input channels from Brightfield, Original target, Green marker, and Magenta marker.")
    return tuple(channels)


def backbone_input_channels(weights_path):
    """Read the backbone's channels. Older headless checkpoints used the original pair."""
    meta_path = Path(weights_path).with_name("meta.json")
    try:
        metadata = json.loads(meta_path.read_text())
    except FileNotFoundError:
        return DEFAULT_INPUT_CHANNELS
    return input_channel_names(metadata.get("input_channels", DEFAULT_INPUT_CHANNELS))


def require_matching_backbone(weights_path, channels):
    trained_channels = backbone_input_channels(weights_path)
    if trained_channels != channels:
        expected = ", ".join(CHANNEL_LABELS[channel] for channel in trained_channels)
        selected = ", ".join(CHANNEL_LABELS[channel] for channel in channels)
        raise ValueError(
            f"The starting backbone expects {expected}. The training selection is {selected}. "
            "Match its channels or choose ImageNet weights."
        )


def require_marker_planes(container, entry, channels):
    markers = [channel for channel in channels if channel in ("green", "magenta")]
    if not markers:
        return
    shape = entry["shape"]
    if (
        not container.metadata.get("marker_channels")
        or len(shape) != 3
        or any(CHANNEL_PLANES[channel] >= shape[0] for channel in markers)
    ):
        labels = ", ".join(CHANNEL_LABELS[channel] for channel in markers)
        raise ValueError(
            f"{container.path.name} is missing {labels}. Export its tiles with "
            "Add two raw marker projections or choose different inputs."
        )


def validate_tile_channels(paths, channels):
    """Check marker availability before training or writing a pooled prediction run."""
    if all(channel in DEFAULT_INPUT_CHANNELS for channel in channels):
        return
    containers = {}
    for path in paths:
        container_path, cell_id = container_and_cell(path)
        container = containers.get(container_path)
        if container is None:
            container = containers[container_path] = get_container(container_path)
        require_marker_planes(container, container.entries[cell_id], channels)
