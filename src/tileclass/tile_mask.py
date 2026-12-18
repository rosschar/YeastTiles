"""Access the segmentation footprint stored in YeastPrep tile containers."""

import numpy as np

from .tile_container import container_and_cell, get_container


def tile_mask(path, plane=None):
    container_path, cell_id = container_and_cell(path)
    container = get_container(container_path)
    declared = container.metadata.get("acquisition_channels")
    if declared is None and not (
        container.path.parent.name == "05_tiles" or "field_shape" in container.metadata
    ):
        return None
    if plane is None:
        plane = container.read(cell_id)
    if plane.ndim != 3 or plane.shape[0] < 3:
        return None
    mask = plane[2]
    if not np.all((mask == 0) | (mask == 255)):
        return None
    return mask != 0
