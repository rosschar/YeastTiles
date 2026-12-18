"""Channel roles shared by exported tiles, model inputs, and checkpoints."""

import json
import re
from pathlib import Path

from ..channel_metadata import channel_label, channel_labels, tile_channel_layout
from ..tile_container import container_and_cell, get_container

DEFAULT_INPUT_CHANNELS = ("brightfield", "target")
CHANNEL_LABELS = {
    "brightfield": channel_label(None, brightfield=True),
    "target": channel_label(None),
}
CHANNEL_PLANES = {"brightfield": 0, "target": 1, "green": 3, "magenta": 4}
MASK_PLANE = 2
ACQUISITION_INPUT = re.compile(r"channel_([1-9][0-9]*)")


def acquisition_input(source_index):
    return f"channel_{source_index + 1}"


def _input_label(channel):
    match = ACQUISITION_INPUT.fullmatch(channel)
    return f"Channel {match[1]}" if match else CHANNEL_LABELS.get(channel, channel_label(None))


def input_channel_names(channels):
    """Validate the ordered intensity channels. The segmentation mask is separate."""
    if (
        not isinstance(channels, (tuple, list))
        or not channels
        or any(
            not isinstance(channel, str)
            or (channel not in CHANNEL_PLANES and not ACQUISITION_INPUT.fullmatch(channel))
            for channel in channels
        )
        or len(set(channels)) != len(channels)
    ):
        raise ValueError("Select one or more distinct image channels.")
    return tuple(channels)


def backbone_input_channels(weights_path):
    """Read the backbone's channels. Older headless checkpoints used the original pair."""
    meta_path = Path(weights_path).with_name("meta.json")
    try:
        metadata = json.loads(meta_path.read_text())
    except FileNotFoundError:
        return DEFAULT_INPUT_CHANNELS
    return input_channel_names(metadata.get("input_channels", DEFAULT_INPUT_CHANNELS))


def require_matching_backbone(weights_path, channels, paths=()):
    trained_channels = backbone_input_channels(weights_path)
    if trained_channels != channels and not _same_input_planes(paths, trained_channels, channels):
        expected = ", ".join(map(_input_label, trained_channels))
        selected = ", ".join(map(_input_label, channels))
        raise ValueError(
            f"The starting backbone expects {expected}. The training selection is {selected}. "
            "Match its channels or choose ImageNet weights."
        )


def _acquisition_planes(metadata):
    planes = {}
    for plane, descriptor in tile_channel_layout(metadata).items():
        if (source := descriptor.get("source_index")) is not None:
            planes.setdefault(acquisition_input(source), (plane, descriptor))
    return planes


def _selection_signature(descriptor):
    return descriptor.get("role") == "brightfield", descriptor.get("emission_nm")


def tile_input_options(container_paths):
    """Numbered options common to all checked fields, plus old two-plane defaults."""
    common = None
    needs_legacy = set()
    unsupported_legacy = set()
    first = {}
    for path in container_paths:
        try:
            metadata = get_container(path).metadata
        except (OSError, ValueError):
            continue
        layout = tile_channel_layout(metadata)
        for key in DEFAULT_INPUT_CHANNELS:
            if CHANNEL_PLANES[key] not in layout:
                unsupported_legacy.add(key)
            elif layout[CHANNEL_PLANES[key]].get("source_index") is None:
                needs_legacy.add(key)
        acquisition = _acquisition_planes(metadata)
        if common is None:
            first = acquisition
            common = dict(first)
        else:
            common = {
                key: pair for key, pair in common.items()
                if key in acquisition
                and _selection_signature(pair[1]) == _selection_signature(acquisition[key][1])
            }

    # A legacy pool can still train from its original brightfield/fluorescence pair.
    labels = {
        key: CHANNEL_LABELS[key] for key in DEFAULT_INPUT_CHANNELS
        if key not in unsupported_legacy and (common is None or key in needs_legacy)
    }
    defaults = list(labels)
    if common:
        descriptors = {key: descriptor for key, (_, descriptor) in common.items()}
        for key, label in channel_labels(descriptors).items():
            labels[key] = label
            if first[key][0] in (0, 1):
                defaults.append(key)
    return labels, tuple(defaults)


def resolve_tile_planes(container, entry, channels):
    """Resolve checkpoint channels against each tile's own acquisition mapping."""
    acquisition = _acquisition_planes(container.metadata) if any(
        channel not in CHANNEL_PLANES for channel in channels
    ) else {}
    shape = entry["shape"]
    planes = []
    for channel in channels:
        if channel in DEFAULT_INPUT_CHANNELS:
            plane = CHANNEL_PLANES[channel]
            declared = container.metadata.get("acquisition_channels")
            if declared is not None and (plane >= len(declared) or declared[plane] is None):
                raise ValueError(f"{container.path.name} lacks a channel required by this legacy checkpoint.")
            if container.metadata.get("direct_input") and (
                declared is None or declared[plane].get("role") != channel
            ):
                raise ValueError(
                    f"{container.path.name} has no matching legacy model input. "
                    "Choose a checkpoint trained on the numbered acquisition channels."
                )
            planes.append(plane)
        elif channel in acquisition and len(shape) == 3 and acquisition[channel][0] < shape[0]:
            planes.append(acquisition[channel][0])
        elif (
            channel in ("green", "magenta") and container.metadata.get("marker_channels")
            and len(shape) == 3 and CHANNEL_PLANES[channel] < shape[0]
        ):
            planes.append(CHANNEL_PLANES[channel])
        else:
            raise ValueError(f"{container.path.name} is missing {_input_label(channel)}.")
    return planes


def _same_input_planes(paths, previous, selected):
    """Permit a legacy checkpoint when both lists resolve to identical planes."""
    if len(previous) != len(selected):
        return False
    checked = set()
    for path in paths:
        container_path, cell_id = container_and_cell(path)
        if container_path in checked:
            continue
        container = get_container(container_path)
        entry = container.entries[cell_id]
        try:
            if resolve_tile_planes(container, entry, previous) != resolve_tile_planes(container, entry, selected):
                return False
        except ValueError:
            return False
        checked.add(container_path)
    return bool(checked)


def brightfield_input_index(path, channels):
    container_path, cell_id = container_and_cell(path)
    container = get_container(container_path)
    planes = resolve_tile_planes(container, container.entries[cell_id], channels)
    layout = tile_channel_layout(container.metadata)
    return next((
        index for index, plane in enumerate(planes)
        if layout.get(plane, {}).get("role") == "brightfield"
    ), None)


def validate_tile_channels(paths, channels):
    """Check marker availability before training or writing a pooled prediction run."""
    containers = {}
    signatures = {}
    for path in paths:
        container_path, cell_id = container_and_cell(path)
        container = containers.get(container_path)
        if container is None:
            container = containers[container_path] = get_container(container_path)
            for channel, (_, descriptor) in _acquisition_planes(container.metadata).items():
                if channel in channels:
                    signature = _selection_signature(descriptor)
                    if signatures.setdefault(channel, signature) != signature:
                        raise ValueError(f"{_input_label(channel)} differs across the selected fields.")
        resolve_tile_planes(container, container.entries[cell_id], channels)
