"""Read PSF settings from the original acquisition, not the reduced TIFF."""

import numpy as np
import pytest
import tifffile

from yeastprep.core.psf_metadata import PSFChannel, read_psf_image_metadata


def _write_ims(path, *, calibrated=True):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("pyvistra")
    with h5py.File(path, "w") as source:
        for index in range(4):
            source.create_dataset(
                f"DataSet/ResolutionLevel 0/TimePoint 0/Channel {index}/Data",
                shape=(16, 20, 20), dtype=np.uint16,
            )
        info = source.create_group("DataSetInfo")
        image = info.create_group("Image")
        if calibrated:
            for axis, extent in enumerate((2.03, 2.03, 6.0)):
                image.attrs[f"ExtMin{axis}"] = b"0"
                image.attrs[f"ExtMax{axis}"] = str(extent).encode()
        for index, (name, wavelength) in enumerate((
            ("Brightfield", None), ("Red marker", b"600"), ("Green marker", b"529 nm"), ("DAPI", b"445")
        )):
            channel = info.create_group(f"Channel {index}")
            channel.attrs["Name"] = name
            if calibrated and wavelength is not None:
                channel.attrs["LSMEmissionWavelength"] = wavelength


def test_ims_uses_same_stem_source_header_and_scope_sidecar(tmp_path):
    raw = tmp_path / "field_10hr.ims"
    _write_ims(raw)
    # The project can contain a second raw format with the same stem.
    (tmp_path / "field_10hr.czi").touch()
    (tmp_path / "field_10hr_full_metadata.txt").write_text(
        "{DisplayName=ConsolidatedLensNumericalAperture, Value=1.42}\n"
        "{DisplayName=ConsolidatedImmersionRefractiveIndex, Value=1.518}\n"
        "StepSize=0.4\nStepCount=16\n", encoding="utf-16",
    )
    metadata = read_psf_image_metadata(
        tmp_path, tmp_path / "01_reduced" / "field_10hr.tiff", brightfield=0
    )

    assert metadata.source == raw
    assert metadata.channels == (
        PSFChannel(1, "Red marker", 600.0),
        PSFChannel(2, "Green marker", 529.0),
        PSFChannel(3, "DAPI", 445.0),
    )
    assert metadata.na == pytest.approx(1.42)
    assert metadata.immersion_ri == pytest.approx(1.518)
    assert metadata.pixel_xy_um == pytest.approx((0.1015, 0.1015))
    assert metadata.spacing_zyx == pytest.approx((0.375, 0.1015, 0.1015))
    assert metadata.axial_range_um == pytest.approx(6.0)


def test_missing_and_conflicting_values_remain_missing(tmp_path):
    raw = tmp_path / "field.ims"
    _write_ims(raw, calibrated=False)
    (tmp_path / "field_metadata.txt").write_text(
        "{DisplayName=ConsolidatedLensNumericalAperture, Value=1.42}\n"
        "{DisplayName=ConsolidatedLensNumericalAperture, Value=1.25}\n", encoding="utf-8"
    )
    metadata = read_psf_image_metadata(tmp_path, "field.tiff")

    assert [channel.name for channel in metadata.channels] == ["Red marker", "Green marker", "DAPI"]
    assert all(channel.emission_nm is None for channel in metadata.channels)
    assert metadata.na is None
    assert metadata.immersion_ri is None
    assert metadata.pixel_xy_um is None
    assert metadata.spacing_zyx is None
    assert metadata.axial_range_um is None


def test_does_not_use_unrelated_acquisition(tmp_path):
    (tmp_path / "other_field.ims").touch()
    with pytest.raises(ValueError, match="No original image"):
        read_psf_image_metadata(tmp_path, "field.tiff")


def test_ome_tiff_psf_metadata_preserves_anisotropic_sampling(tmp_path):
    raw = tmp_path / "field.ome.tif"
    tifffile.imwrite(
        raw, np.zeros((4, 3, 8, 8), dtype=np.uint16), ome=True, photometric="minisblack",
        metadata={
            "axes": "ZCYX", "PhysicalSizeX": 0.094, "PhysicalSizeY": 0.11,
            "PhysicalSizeZ": 230, "PhysicalSizeZUnit": "nm",
            "Channel": {"Name": ["Brightfield", "Blue", "Green"],
                        "EmissionWavelength": [None, 445, 529]},
        },
    )
    metadata = read_psf_image_metadata(tmp_path, raw)
    assert metadata.channels == (PSFChannel(1, "Blue", 445), PSFChannel(2, "Green", 529))
    assert metadata.spacing_zyx == pytest.approx((0.23, 0.11, 0.094))
