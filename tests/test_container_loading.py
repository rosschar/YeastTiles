"""Confirms the two pixel-reading chokepoints (tileclass.load_thumbnail's
load_plane, tileclass.training.dataset's load_masked_crop) transparently
read through a packed .tiles container via its virtual
"<fov_id>.tiles/<cell_id>" reference, same as they'd read a real file.
"""

import numpy as np
import pytest

from tileclass.load_thumbnail import load_plane
from tileclass.scan import scan_container
from tileclass.tile_container import write_container
from tileclass.training.channels import tile_input_options, validate_tile_channels
from tileclass.training.dataset import load_masked_crop


def _write_masked_crop_container(path, cell_id="fov_cell00001"):
    brightfield = np.full((8, 8), 100, dtype=np.uint8)
    fluorescence = np.full((8, 8), 200, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 255
    crop = np.stack([brightfield, fluorescence, mask], axis=0)
    write_container(path, [(cell_id, 1, crop)])
    return crop


def test_load_plane_reads_through_container(tmp_path):
    container_path = tmp_path / "fov.tiles"
    crop = _write_masked_crop_container(container_path)

    plane = load_plane(f"{container_path}/fov_cell00001")
    assert np.array_equal(plane, crop)


def test_load_masked_crop_reads_through_container(tmp_path):
    container_path = tmp_path / "fov.tiles"
    _write_masked_crop_container(container_path)

    result = load_masked_crop(f"{container_path}/fov_cell00001")
    assert result.shape == (2, 8, 8)
    assert result.dtype == np.float32
    # Inside the mask (255): brightfield/fluorescence scaled to [0, 1].
    assert np.isclose(result[0, 4, 4], 100 / 255)
    assert np.isclose(result[1, 4, 4], 200 / 255)
    # Outside the mask: zeroed regardless of the underlying pixel value.
    assert result[0, 0, 0] == 0
    assert result[1, 0, 0] == 0


def test_marker_selection_preserves_input_order_and_applies_original_mask(tmp_path):
    container_path = tmp_path / "fov.tiles"
    cell_id = "fov_cell00001"
    tile = _write_masked_crop_container(container_path)
    path = container_path / cell_id
    original_input = load_masked_crop(path)
    with pytest.raises(ValueError, match="missing Channel number unavailable"):
        load_masked_crop(path, ("green",))

    tile = np.concatenate((tile, np.full((2, 8, 8), [64, 128], dtype=np.uint8)
                           if False else np.stack([np.full((8, 8), value, dtype=np.uint8)
                                                   for value in (64, 128)])))
    write_container(container_path, [(cell_id, 1, tile)], metadata={"marker_channels": [1, 2]})
    np.testing.assert_array_equal(load_masked_crop(path), original_input)
    result = load_masked_crop(path, ("magenta", "green"))
    expected = (tile[[4, 3]].astype(np.float64) / 255).astype(np.float32) * (tile[2] == 255)
    np.testing.assert_array_equal(result, expected)


def test_numbered_inputs_follow_acquisition_identity_across_plane_orders(tmp_path):
    bf = {"source_index": 2, "role": "brightfield"}
    blue = {"source_index": 0, "emission_nm": 445}
    green = {"source_index": 1, "emission_nm": 510}
    cells = _write_masked_crop_container(tmp_path / "legacy.tiles")
    green_plane = np.full_like(cells[0], 75)
    container_paths = [tmp_path / "one.tiles", tmp_path / "two.tiles"]
    write_container(
        container_paths[0], [("cell", 1, np.stack([*cells, green_plane]))],
        metadata={"acquisition_channels": [bf, blue, None, green]},
    )
    write_container(
        container_paths[1], [("cell", 1, np.stack([cells[0], green_plane, cells[2], cells[1]]))],
        metadata={"acquisition_channels": [bf, green, None, blue]},
    )
    labels, _ = tile_input_options(container_paths)
    assert labels == {
        "channel_1": "Channel 1: 445 nm",
        "channel_2": "Channel 2: 510 nm",
        "channel_3": "Channel 3: Brightfield",
    }
    selection = ("channel_2", "channel_1", "channel_3")
    paths = [path / "cell" for path in container_paths]
    validate_tile_channels(paths, selection)
    a, b = (load_masked_crop(path, selection) for path in paths)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a[:, 4, 4], np.array([75, 200, 100]) / 255)


def test_scan_container_returns_natsorted_virtual_paths(tmp_path):
    container_path = tmp_path / "fov.tiles"
    cells = [
        (f"fov_cell{label:05d}", label, np.zeros((3, 4, 4), dtype=np.uint8))
        for label in (2, 10, 1)
    ]
    write_container(container_path, cells)

    paths = scan_container(container_path)
    assert paths == [
        f"{container_path}/fov_cell00001",
        f"{container_path}/fov_cell00002",
        f"{container_path}/fov_cell00010",
    ]
