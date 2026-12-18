"""Acquisition channel identities shared by YeastPrep and Tile Viewer."""

import math


def wavelength_nm(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def channel_label(source_index, emission_nm=None, *, brightfield=False):
    prefix = f"Channel {source_index + 1}" if source_index is not None else "Channel number unavailable"
    wavelength = wavelength_nm(emission_nm)
    if brightfield:
        detail = "Brightfield"
    elif wavelength is not None:
        detail = f"{wavelength:g} nm"
    else:
        detail = "wavelength unavailable"
    return f"{prefix}: {detail}"


def tile_channel_layout(metadata):
    """Map stored plane indices to acquisition descriptors, with legacy fallback."""
    if "acquisition_channels" in metadata:
        return {
            plane: descriptor
            for plane, descriptor in enumerate(metadata["acquisition_channels"])
            if descriptor is not None and plane != 2
        }
    channels = {
        0: {"source_index": None, "role": "brightfield"},
        1: {"source_index": None, "role": "fluorescence"},
    }
    for plane, source in enumerate(metadata.get("marker_channels", ()), start=3):
        channels[plane] = {"source_index": source, "role": "fluorescence"}
    return channels


def channel_labels(descriptors):
    """Create rows in acquisition order while preserving stored plane indices."""
    return {
        plane: channel_label(
            descriptor.get("source_index"), descriptor.get("emission_nm"),
            brightfield=descriptor.get("role") == "brightfield",
        )
        for plane, descriptor in sorted(
            descriptors.items(),
            key=lambda item: (
                item[1].get("source_index") is None,
                item[1].get("source_index") if item[1].get("source_index") is not None else item[0],
            ),
        )
    }
