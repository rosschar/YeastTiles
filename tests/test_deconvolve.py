"""Tests for yeastprep.core.deconvolve, on small synthetic images and a
Gaussian stand-in PSF written to tmp_path (no mocking)."""

import numpy as np
import pytest
import tifffile
from pyvistra.io import save_tiff

from yeastprep.core import deconvolve as deconvolve_module
from yeastprep.core.combined_tiff import (
    ChannelDescriptor,
    combine_channels,
    read_combined_tiff,
    read_processed_tiff,
    write_processed_tiff,
)
from yeastprep.core.deconvolve import (
    DeconvolveParams,
    deconvolve_and_save,
    effective_background,
    psf_spacing_problem,
    read_pixel_size_um,
    run_deconvolve,
    sibling_psfs,
)


def test_sibling_psfs_match_exact_wavelength_and_skip_ambiguous_files(tmp_path):
    for name in ("psf_445nm.tif", "PSF_510.tiff", "another_510_nm.tif", "psf_1510nm.tif", "notes_640nm.txt"):
        (tmp_path / name).touch()
    paths, ambiguous = sibling_psfs(
        tmp_path / "psf_445nm.tif", {1: 445.0, 2: 510.0, 3: 640.0, 4: 151.0}
    )
    assert paths == {1: str(tmp_path / "psf_445nm.tif")}
    assert ambiguous == [2]


def _synthetic_image(Ny=16, Nx=16, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(Ny, Nx)).astype(np.uint16)


def test_run_deconvolve_disabled_is_passthrough():
    target = _synthetic_image()
    result = run_deconvolve(target, DeconvolveParams(enabled=False))
    assert result is target


def test_run_deconvolve_enabled_requires_psf_path():
    target = _synthetic_image()
    with pytest.raises(ValueError, match="PSF"):
        run_deconvolve(target, DeconvolveParams(enabled=True, psf_path=None))


def test_deconvolve_and_save_disabled_passthrough(tmp_path):
    path = tmp_path / "sample.tiff"
    brightfield = _synthetic_image(seed=0)
    target = _synthetic_image(seed=1)
    save_tiff(path, combine_channels(brightfield, target), input_axes="CYX")
    outdir = tmp_path / "03_deconvolved"

    result = deconvolve_and_save(path, outdir, DeconvolveParams(enabled=False))

    assert result.success, result.error
    assert result.output_path.exists()
    out_bf, out_target, _ = read_combined_tiff(result.output_path)
    assert np.array_equal(out_bf, brightfield)
    assert np.array_equal(out_target, target)


def test_deconvolve_and_save_processes_selected_fluorescence_channels(
    tmp_path, monkeypatch
):
    path = tmp_path / "sample.tiff"
    channels = tuple(_synthetic_image(seed=index).astype(np.float32) for index in range(4))
    descriptors = (
        ChannelDescriptor(0, "Brightfield", "brightfield"),
        ChannelDescriptor(1, "DAPI", "target"),
        ChannelDescriptor(2, "Green", "fluorescence"),
        ChannelDescriptor(3, "Red", "fluorescence"),
    )
    write_processed_tiff(path, channels, (1.0, 0.1, 0.1), descriptors=descriptors)
    calls = []

    def fake_run(image, params, pixel_size_um, n_z, channel):
        calls.append(channel)
        return np.full_like(image, channel * 100)

    monkeypatch.setattr(deconvolve_module, "run_deconvolve", fake_run)
    params = DeconvolveParams(
        enabled=True,
        channels=(1, 3),
        psf_paths={1: "dapi.tif", 3: "red.tif"},
    )
    result = deconvolve_and_save(path, tmp_path / "out", params)

    assert result.success, result.error
    output, _scale, output_descriptors = read_processed_tiff(result.output_path)
    assert calls == [1, 3]
    assert np.array_equal(output[0], channels[0].astype(np.uint16))
    assert np.all(output[1] == 100)
    assert np.array_equal(output[2], channels[2])
    assert np.all(output[3] == 300)
    assert output_descriptors == descriptors


def test_deconvolve_and_save_reports_failure_without_raising(tmp_path):
    missing_path = tmp_path / "does_not_exist.tiff"
    result = deconvolve_and_save(missing_path, tmp_path / "out", DeconvolveParams(enabled=False))
    assert not result.success
    assert result.error is not None


# ----------------------------------------------------------------------
# PSF pixel spacing must match the image's (divided by zoom)


def _gaussian_psf(n=9, sigma=1.2) -> np.ndarray:
    y, x = np.mgrid[:n, :n] - n // 2
    psf = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return (psf / psf.sum()).astype(np.float32)[None]


def _write_sample(path, pixel_um):
    image = combine_channels(_synthetic_image(seed=0), _synthetic_image(seed=1) + 100)
    save_tiff(path, image, scale=(1.0, pixel_um, pixel_um), input_axes="CYX")


def test_read_pixel_size_round_trips_and_ignores_uncalibrated_tiffs(tmp_path):
    from yeastprep.core.psf_calc import save_psf

    save_psf(tmp_path / "psf.tif", _gaussian_psf(), (0.1, 0.065, 0.065))
    assert read_pixel_size_um(tmp_path / "psf.tif") == pytest.approx(0.065, rel=1e-4)

    tifffile.imwrite(tmp_path / "plain.tif", np.zeros((4, 4), np.uint16))
    assert read_pixel_size_um(tmp_path / "plain.tif") is None


def test_psf_spacing_problem():
    assert psf_spacing_problem(0.065, 0.065) is None
    assert psf_spacing_problem(0.0325, 0.065, zoom=2) is None
    assert psf_spacing_problem(None, 0.065) is None  # can't check: allowed
    assert psf_spacing_problem(0.065, None) is None

    problem = psf_spacing_problem(0.094, 0.065)
    assert "0.0940 um" in problem and "0.0650 um" in problem
    assert "zoom" in psf_spacing_problem(0.065, 0.065, zoom=2)


def test_deconvolve_and_save_refuses_a_mismatched_psf(tmp_path):
    from yeastprep.core.psf_calc import save_psf

    sample = tmp_path / "sample.tiff"
    _write_sample(sample, pixel_um=0.065)
    nyquist_psf = tmp_path / "psf_nyquist.tif"
    save_psf(nyquist_psf, _gaussian_psf(), (0.1, 0.094, 0.094))

    result = deconvolve_and_save(
        sample, tmp_path / "out", DeconvolveParams(enabled=True, psf_path=str(nyquist_psf))
    )
    assert not result.success
    assert "Recompute the PSF" in result.error
    assert not (tmp_path / "out" / "sample.tiff").exists()


def test_deconvolve_and_save_runs_with_a_matching_psf(tmp_path):
    from yeastprep.core.psf_calc import save_psf

    sample = tmp_path / "sample.tiff"
    _write_sample(sample, pixel_um=0.065)
    psf = tmp_path / "psf.tif"
    save_psf(psf, _gaussian_psf(), (0.1, 0.065, 0.065))

    result = deconvolve_and_save(
        sample,
        tmp_path / "out",
        # The fixture records no z-slice count, so no offset to scale.
        DeconvolveParams(enabled=True, psf_path=str(psf), camera_offset=0.0, num_iter=2),
    )
    assert result.success, result.error
    out_bf, out_target, scale = read_combined_tiff(result.output_path)
    assert out_target.shape == (16, 16)
    assert scale[2] == pytest.approx(0.065, rel=1e-4)
    assert out_bf.dtype == np.uint16
    assert out_target.dtype == np.float32
    assert out_target.min() >= 0


def test_deconvolve_keeps_float_counts_past_uint16(tmp_path):
    from yeastprep.core.psf_calc import save_psf

    psf = tmp_path / "psf.tif"
    save_psf(psf, _gaussian_psf(), (0.1, 0.065, 0.065))
    # Summed counts well past 65535, as 01_reduced/ stores them.
    target = (_synthetic_image(seed=1).astype(np.float32) + 100) * 1000

    out = run_deconvolve(
        target, DeconvolveParams(enabled=True, psf_path=str(psf), num_iter=2), 0.065, n_z=40
    )
    assert out.dtype == np.float32
    assert out.min() >= 0
    assert out.max() > 65535  # counts, not a 16-bit stretch


def test_a_zinger_does_not_crush_a_dim_cell(tmp_path):
    """A single hot pixel 10^5x brighter than a dim spot: after
    deconvolution the dim spot must still be there, in counts, and still
    stretch to full range in a tile crop that doesn't include the zinger."""
    from yeastprep.core.psf_calc import save_psf
    from yeastprep.core.tiles import to_uint8

    psf = tmp_path / "psf.tif"
    save_psf(psf, _gaussian_psf(), (0.1, 0.065, 0.065))
    n = 64
    yy, xx = np.mgrid[:n, :n]
    target = 50.0 + 20.0 * np.exp(-((yy - 16) ** 2 + (xx - 16) ** 2) / (2 * 2.0**2))
    target[48, 48] = 5e6  # the zinger
    target = target.astype(np.float32)

    out = run_deconvolve(
        target,
        DeconvolveParams(enabled=True, psf_path=str(psf), camera_offset=0.0, background=50.0,
                         num_iter=20),
        0.065,
    )
    spot = out[8:25, 8:25]
    assert spot[8, 8] > 10 * np.median(out[:, 32:40])  # dim spot well above its surroundings
    crop = to_uint8(spot, 0.1, 99.9)
    assert crop.max() == 255 and crop[8, 8] > 200


def test_float_target_file_round_trips_uint16_brightfield(tmp_path):
    path = tmp_path / "sample.tiff"
    brightfield = _synthetic_image(seed=0)
    target = _synthetic_image(seed=1).astype(np.float32) * 1000.5
    save_tiff(path, combine_channels(brightfield, target), input_axes="CYX")

    out_bf, out_target, _ = read_combined_tiff(path)
    assert out_bf.dtype == np.uint16
    assert np.array_equal(out_bf, brightfield)
    assert out_target.dtype == np.float32
    assert np.array_equal(out_target, target)


def test_effective_background_scales_camera_offset_by_z_count():
    params = DeconvolveParams(camera_offset=100.0, background=5.0)
    assert effective_background(params, 41) == 4105.0
    with pytest.raises(ValueError, match="z-slices"):
        effective_background(params, None)
    # No offset to scale: a file without a count is fine.
    assert effective_background(DeconvolveParams(camera_offset=0.0, background=5.0), None) == 5.0


def test_deconvolve_and_save_carries_z_count_forward(tmp_path):
    from yeastprep.core.combined_tiff import read_z_count, write_combined_tiff
    from yeastprep.core.psf_calc import save_psf

    sample = tmp_path / "sample.tiff"
    target = _synthetic_image(seed=1).astype(np.float32) + 100 * 3
    write_combined_tiff(sample, _synthetic_image(seed=0), target, (1.0, 0.065, 0.065), n_z=3)
    psf = tmp_path / "psf.tif"
    save_psf(psf, _gaussian_psf(), (0.1, 0.065, 0.065))

    result = deconvolve_and_save(
        sample,
        tmp_path / "out",
        DeconvolveParams(enabled=True, psf_path=str(psf), camera_offset=100.0, num_iter=2),
    )
    assert result.success, result.error
    assert read_z_count(result.output_path) == 3
