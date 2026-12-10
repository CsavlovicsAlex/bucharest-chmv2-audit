"""Synthetic RQ2 validation and paired-unit tests; no study results."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

SPEC = importlib.util.spec_from_file_location('rq2_delivery', Path(__file__).resolve().parents[1] / '12_audit_rq2_delivery.py')
audit = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(audit)


def files(tmp_path, *, bad=None, shift=False):
    images = tmp_path / 'images'; images.mkdir()
    with rasterio.open(images / 'source.tif', 'w', driver='GTiff', width=2, height=2, count=3,
                       dtype='uint8', crs=32635, nodata=0, transform=from_origin(0, 2, 1, 1)) as ds:
        ds.write(np.ones((3, 2, 2), dtype='uint8'))
    path = tmp_path / 'prediction.tif'
    values = np.array([[0, 2], [3, 4]], dtype='float32')
    if bad is not None: values[0, 1] = bad
    with rasterio.open(path, 'w', driver='GTiff', width=2, height=2, count=1,
                       dtype='float32', crs=32635, nodata=-9999,
                       transform=from_origin(1 if shift else 0, 2, 1, 1)) as ds:
        ds.write(values, 1); ds.set_band_description(1, 'canopy_height_m')
        ds.update_tags(units='metres', source_file='source.tif', model=audit.MODEL,
                       chip_size_px='512', chip_overlap='.5', blend_window='hann')
    # Canonical metadata representation.
    with rasterio.open(path, 'r+') as ds: ds.update_tags(chip_overlap='0.5')
    return path, images


def test_valid_zero_grid_and_fingerprint(tmp_path):
    path, images = files(tmp_path)
    result = audit.validate_prediction(path, images)
    assert result['status'] == 'pass'
    assert result['whole_cutout']['min_m'] == 0
    assert result['whole_cutout']['valid_fraction'] == 1
    assert len(result['sha256']) == 64


@pytest.mark.parametrize('bad,reason', [(np.nan, 'nonfinite_pixels'), (np.inf, 'nonfinite_pixels'),
                                      (100, 'outside_explicit_model_range'), (-1, 'outside_explicit_model_range')])
def test_invalid_prediction_reported_without_edits(tmp_path, bad, reason):
    path, images = files(tmp_path, bad=bad)
    before = audit.fingerprint(path)
    result = audit.validate_prediction(path, images)
    assert reason in result['failures']
    assert audit.fingerprint(path) == before


def test_grid_mismatch_not_accepted(tmp_path):
    path, images = files(tmp_path, shift=True)
    assert 'imagery_grid_mismatch' in audit.validate_prediction(path, images)['failures']


def test_crown_sign_and_equal_weights():
    pairs = [dict(median_height_a_m=10, median_height_b_m=5, valid_pixel_fraction_a=1, valid_pixel_fraction_b=1),
             dict(median_height_a_m=2, median_height_b_m=3, valid_pixel_fraction_a=.5, valid_pixel_fraction_b=1)]
    result = audit.paired_summary(pairs, 3)
    assert result['signed_change_resampled_minus_native_m']['mean'] == -2
    assert result['absolute_difference_m']['mean'] == 3
    assert result['complete_support_pairs'] == 1
    assert result['paired_percent'] == pytest.approx(200 / 3)
