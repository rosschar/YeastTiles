"""Pipeline tests using a synthetic multi-channel TIFF stack -- no real
acquisition file needed. Exercises the full load -> flatten -> save path
through pyvistra's actual I/O (not mocked), the same way process_and_save
will run against real data.
"""

import os
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile
from pyvistra.io import save_tiff

from yeastprep.core.channels import ChannelSelection
from yeastprep.core.cli import main as batch_main
from yeastprep.core.combined_tiff import (
    BRIGHTFIELD_CHANNEL,
    TARGET_CHANNEL,
    load_brightfield_channel,
    read_combined_tiff,
    read_channel_descriptors,
    read_processed_tiff,
    read_z_count,
)
from yeastprep.core.pipeline import (
    FlattenFieldParams,
    LoadedVolume,
    compute_focal_slice,
    compute_focus_diagnostics,
    load_volume,
    process_and_save,
    sum_project,
)
from yeastprep.core.project import stage_file_status

CHANNELS = ChannelSelection(brightfield=0, projection=1)


def _write_synthetic_stack(
    path, Nz=8, Ny=32, Nx=32, scale=(0.3, 0.1, 0.1), n_channels=2
):
    rng = np.random.default_rng(0)
    data = rng.integers(0, 1000, size=(n_channels, Nz, Ny, Nx)).astype(np.uint16)
    save_tiff(path, data, scale=scale, input_axes="CZYX")
    return data


def test_load_volume_slices_correct_channels(tmp_path):
    path = tmp_path / "synthetic.tif"
    data = _write_synthetic_stack(path)

    volume = load_volume(path, CHANNELS)

    assert volume.img3d.shape == data.shape[1:]
    assert volume.projection3d.shape == data.shape[1:]
    assert np.array_equal(volume.img3d, data[0])
    assert np.array_equal(volume.projection3d, data[1])
    assert volume.scale == (0.3, 0.1, 0.1)


def test_compute_focus_diagnostics_and_focal_slice_shapes(tmp_path):
    path = tmp_path / "synthetic.tif"
    _write_synthetic_stack(path, Nz=8, Ny=32, Nx=32)
    volume = load_volume(path, CHANNELS)
    params = FlattenFieldParams(num_tiles_y=4, num_tiles_x=4)

    diagnostics = compute_focus_diagnostics(volume, params)
    assert diagnostics.coarse_focal_indices.shape == (4, 4)
    assert diagnostics.fine_focus_indices.shape == (32, 32)

    focal_slice = compute_focal_slice(volume, diagnostics, params)
    assert focal_slice.shape == (32, 32)
    assert focal_slice.dtype == np.uint16


def test_sum_project(tmp_path):
    path = tmp_path / "synthetic.tif"
    data = _write_synthetic_stack(path)
    volume = load_volume(path, CHANNELS)

    projected = sum_project(volume)
    assert projected.shape == data.shape[2:]
    assert projected.dtype == np.float32
    # Raw summed counts, not rescaled.
    assert np.array_equal(projected, data[1].sum(axis=0, dtype=np.int64))


def test_sum_project_keeps_sums_past_uint16_without_wrapping_or_rescaling():
    projection3d = np.zeros((40, 1, 3), dtype=np.uint16)
    projection3d[:, 0, 1] = 1000  # sums to 40000
    projection3d[:, 0, 2] = 3000  # sums to 120000 -- would wrap as uint16
    volume = LoadedVolume(Path("x"), projection3d, projection3d, (1.0, 1.0, 1.0))
    assert sum_project(volume).tolist() == [[0, 40000, 120000]]


def test_process_and_save_round_trips(tmp_path):
    path = tmp_path / "synthetic.tif"
    _write_synthetic_stack(path, Nz=8, Ny=32, Nx=32)

    outdir = tmp_path / "processed"
    params = FlattenFieldParams(num_tiles_y=4, num_tiles_x=4)

    result = process_and_save(path, outdir, params, CHANNELS)

    assert result.success, result.error
    assert result.output_path.exists()

    combined = tifffile.imread(result.output_path)
    assert combined.shape == (2, 32, 32)
    # Float32 for the target's summed counts; brightfield reads back uint16.
    assert combined.dtype == np.float32

    brightfield = load_brightfield_channel(result.output_path)
    assert brightfield.dtype == np.uint16
    assert read_z_count(result.output_path) == 8
    assert np.array_equal(brightfield, combined[BRIGHTFIELD_CHANNEL])
    assert not np.array_equal(combined[BRIGHTFIELD_CHANNEL], combined[TARGET_CHANNEL])


def test_process_and_save_projects_every_fluorescence_channel(tmp_path):
    path = tmp_path / "synthetic.tif"
    data = _write_synthetic_stack(path, Nz=8, Ny=32, Nx=32, n_channels=4)
    selection = ChannelSelection(brightfield=2, projection=0)

    result = process_and_save(
        path,
        tmp_path / "processed",
        FlattenFieldParams(num_tiles_y=4, num_tiles_x=4),
        selection,
    )

    assert result.success, result.error
    processed, _scale, descriptors = read_processed_tiff(result.output_path)
    assert len(processed) == 4
    assert [descriptor.source_index for descriptor in descriptors] == [2, 0, 1, 3]
    assert [descriptor.role for descriptor in descriptors] == [
        "brightfield", "target", "fluorescence", "fluorescence"
    ]
    for output_index, source_index in enumerate((0, 1, 3), start=1):
        assert np.array_equal(
            processed[output_index], data[source_index].sum(axis=0, dtype=np.int64)
        )
    assert read_channel_descriptors(result.output_path) == descriptors


@pytest.mark.parametrize(
    ("height", "width", "percent", "y_range", "x_range"),
    [
        (40, 40, 10, slice(4, 36), slice(4, 36)),
        (43, 62, 10, slice(5, 38), slice(14, 47)),
        (40, 60, 20, slice(8, 32), slice(18, 42)),
    ],
)
def test_crop_keeps_same_center_on_both_channels(
    tmp_path, height, width, percent, y_range, x_range
):
    path = tmp_path / "synthetic.tif"
    _write_synthetic_stack(path, Ny=height, Nx=width, scale=(0.3, 0.1, 0.15))
    base_params = FlattenFieldParams(num_tiles_y=4, num_tiles_x=4)
    params = FlattenFieldParams(num_tiles_y=4, num_tiles_x=4, crop_border_percent=percent)

    full = process_and_save(path, tmp_path / "full", base_params, CHANNELS)
    cropped = process_and_save(path, tmp_path / "cropped", params, CHANNELS)
    assert full.success, full.error
    assert cropped.success, cropped.error
    full_bf, full_target, full_scale = read_combined_tiff(full.output_path)
    cropped_bf, cropped_target, cropped_scale = read_combined_tiff(cropped.output_path)

    assert np.array_equal(cropped_bf, full_bf[y_range, x_range])
    assert np.array_equal(cropped_target, full_target[y_range, x_range])
    assert cropped_bf.shape[0] == cropped_bf.shape[1]
    assert cropped_scale == full_scale
    assert read_z_count(cropped.output_path) == 8

    volume = load_volume(path, CHANNELS)
    diagnostics = compute_focus_diagnostics(volume, params)
    assert diagnostics.fine_focus_indices.shape == (height, width)
    assert np.array_equal(compute_focal_slice(volume, diagnostics, params), cropped_bf)


def test_size_changing_crop_preserves_existing_reduced_image(tmp_path):
    path = tmp_path / "synthetic.tif"
    _write_synthetic_stack(path, Ny=40, Nx=40)
    outdir = tmp_path / "processed"
    params = FlattenFieldParams(num_tiles_y=4, num_tiles_x=4)
    full = process_and_save(path, outdir, params, CHANNELS)
    assert full.success, full.error
    original = full.output_path.read_bytes()

    params.crop_border_percent = 10
    result = process_and_save(path, outdir, params, CHANNELS)
    assert not result.success
    assert "separate project/output folder" in result.error
    assert full.output_path.read_bytes() == original


def test_batch_cli_applies_crop(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _write_synthetic_stack(input_dir / "synthetic.tif", Ny=40, Nx=60)
    output_dir = tmp_path / "output"

    assert batch_main(
        [
            str(input_dir), str(output_dir), "--pattern", "*.tif",
            "--num-tiles-y", "4", "--num-tiles-x", "4", "--crop-border-percent", "10",
        ]
    ) == 0
    assert tifffile.imread(output_dir / "01_reduced" / "synthetic.tiff").shape == (2, 32, 32)


def test_process_and_save_reports_failure_without_raising(tmp_path):
    missing_path = tmp_path / "does_not_exist.tif"
    outdir = tmp_path / "processed"

    result = process_and_save(missing_path, outdir)

    assert not result.success
    assert result.error is not None


def test_stage_file_status_before_and_after_processing(tmp_path):
    path = tmp_path / "synthetic.tif"
    _write_synthetic_stack(path, Nz=8, Ny=32, Nx=32)
    raw_folder = tmp_path / "raw"
    raw_folder.mkdir()
    raw_path = raw_folder / "synthetic.tiff"
    raw_path.write_bytes(b"")
    outdir = tmp_path / "reduced"

    assert stage_file_status(outdir, upstream_dir=raw_folder) == {}

    result = process_and_save(path, outdir)
    assert result.success

    statuses = stage_file_status(outdir, upstream_dir=raw_folder)
    assert statuses["synthetic"].exists
    assert statuses["synthetic"].up_to_date


def test_stage_file_status_stale_after_upstream_file_touched(tmp_path):
    path = tmp_path / "synthetic.tif"
    _write_synthetic_stack(path, Nz=8, Ny=32, Nx=32)
    raw_folder = tmp_path / "raw"
    raw_folder.mkdir()
    raw_path = raw_folder / "synthetic.tiff"
    raw_path.write_bytes(b"")
    outdir = tmp_path / "reduced"
    process_and_save(path, outdir)

    # Simulate the upstream file being re-produced after this stage ran --
    # the saved output is now stale and shouldn't be reported as current.
    future = time.time() + 10
    os.utime(raw_path, (future, future))

    statuses = stage_file_status(outdir, upstream_dir=raw_folder)
    assert not statuses["synthetic"].up_to_date
