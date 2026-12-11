"""Synthetic regressions for PR #5 follow-up; no scientific evidence is processed."""
import csv
import importlib.util
import json
import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

BASE = Path(__file__).resolve().parents[1]


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


score = load('pr5_score', '08_score_crowns_and_controls.py')
physics = load('pr5_physics', '10_audit_offnadir_effects.py')
rq1 = load('pr5_rq1', '13_analyze_rq1_offnadir_predictions.py')


def raster(path, data, transform):
    with rasterio.open(path, 'w', driver='GTiff', width=data.shape[1], height=data.shape[0],
                       count=1, dtype='float32', crs=32635, transform=transform, nodata=-9999) as ds:
        ds.write(data.astype('float32'), 1)
        ds.set_band_description(1, 'canopy_height_m')
        ds.update_tags(units='metres')
    return path


def test_shared_cloud_mask_skips_other_grids_and_records_actual_support(tmp_path, caplog):
    first = raster(tmp_path/'east_chmv2.tif', np.array([[10, 2], [2, 2]]), from_origin(0, 2, 1, 1))
    second = raster(tmp_path/'park_chmv2.tif', np.full((4, 4), 4), from_origin(0, 2, .5, .5))
    mask = raster(tmp_path/'cloud.tif', np.array([[1, 0], [0, 0]]), from_origin(0, 2, 1, 1))
    crowns = tmp_path/'crowns.geojson'
    gpd.GeoDataFrame({'crown_id': [1]}, geometry=[box(0, 0, 2, 2)], crs=32635).to_file(crowns)
    config = tmp_path/'config.yaml'
    config.write_text(f'crs: EPSG:32635\npaths:\n  predictions: {tmp_path}\n')
    out = tmp_path/'out'
    with caplog.at_level(logging.WARNING):
        assert score.main(['--config', str(config), '--crowns', str(crowns), '--cloud-mask', str(mask),
                           '--output-dir', str(out)]) == 0
    rows = pd.read_csv(out/'all_feature_statistics.csv').set_index('prediction_id')
    assert rows.loc[first.stem, 'valid_pixel_count'] == 3
    assert rows.loc[first.stem, 'mean_m'] == 2
    assert rows.loc[second.stem, 'valid_pixel_count'] == 16
    assert 'grid mismatch' in caplog.text
    provenance = json.loads((out/'run_provenance.json').read_text())['cloud_masks_by_prediction']
    assert {r['prediction_id']: r['reason'] for r in provenance} == {
        first.stem: 'shared_mask_matching_grid', second.stem: 'shared_mask_skipped_grid_mismatch'}


def test_mask_mappings_override_shared_and_fail_early_on_bad_assignment(tmp_path):
    tr = from_origin(0, 2, 1, 1)
    p = raster(tmp_path/'p.tif', np.ones((2, 2)), tr)
    q = raster(tmp_path/'q.tif', np.ones((2, 2)), tr)
    a = raster(tmp_path/'a.tif', np.zeros((2, 2)), tr)
    b = raster(tmp_path/'b.tif', np.ones((2, 2)), tr)
    selected, records = score.select_cloud_masks([p, q], a, [f'q={b}'])
    assert selected == {'p': a, 'q': b}
    assert records[1]['reason'] == 'explicit_prediction_mapping'
    with pytest.raises(ValueError, match='Duplicate'):
        score.select_cloud_masks([p], None, [f'p={a}', f'p={b}'])
    with pytest.raises(ValueError, match='undiscovered'):
        score.select_cloud_masks([p], None, [f'missing={a}'])
    with pytest.raises(ValueError, match='Expected'):
        score.select_cloud_masks([p], None, ['p'])
    wrong = raster(tmp_path/'wrong.tif', np.zeros((2, 2)), from_origin(10, 2, 1, 1))
    with pytest.raises(ValueError, match='does not match'):
        score.select_cloud_masks([p], None, [f'p={wrong}'])
    with pytest.raises(rasterio.errors.RasterioIOError):
        score.select_cloud_masks([p], tmp_path/'missing.tif', [])
    bad = raster(tmp_path/'bad.tif', np.full((2, 2), 2), tr)
    with pytest.raises(ValueError, match='0=clear'):
        score.select_cloud_masks([p], bad, [])


@pytest.mark.parametrize('default_exists', [False, True])
def test_optional_coregistration_main(tmp_path, default_exists):
    metadata = tmp_path/'scene_metadata.csv'
    metadata.write_text('scene_id,incidence_deg,off_nadir_deg,sat_azimuth_deg\n'
                        'kompsat_east_20210729,15,14,190\nkompsat_east_20220719,26,24,260\n')
    reg = tmp_path/'registration_validation_east.json'
    reg.write_text(json.dumps({'summary': {'method': 'independent_holdout_patches_on_exported_cutouts',
                                         'n_measured': 1},
                               'points': [{'dE_residual_m': .1, 'dN_residual_m': -.2}]}))
    config = tmp_path/'config.yaml'; config.write_text(f'paths:\n  processed: {tmp_path}\n')
    coreg = tmp_path/'coregistration_east.json'
    if default_exists:
        coreg.write_text(json.dumps({'coregistration': {'synthetic': True}}))
    out = tmp_path/'out'
    assert physics.main(['--config', str(config), '--output-dir', str(out)]) == 0
    result = json.loads((out/'offnadir_audit.json').read_text())
    assert result['ground_offset_and_transform'] == ({'synthetic': True} if default_exists else None)
    assert result['inputs']['coregistration'] == (str(coreg.resolve()) if default_exists else None)
    assert (out/'theoretical_relief.png').is_file()
    assert (out/'independent_ground_residuals.png').is_file()
    with pytest.raises(FileNotFoundError):
        physics.main(['--config', str(config), '--coregistration', str(tmp_path/'missing.json'),
                      '--output-dir', str(tmp_path/'explicit_missing')])


def test_small_area_centered_sharp_peak_has_full_search_competitor():
    rng = np.random.default_rng(45)
    a = 5 + rng.normal(size=(110, 120))
    valid = np.ones(a.shape, bool)
    result = rq1.correlation(a, a, valid, valid, valid, from_origin(0, 0, .6, .6),
                             max_shift_px=50, threshold_m=None, min_pixels=1000)
    assert result['coarse_surface_pixel_stride'] == 1
    assert result['diagnostic_peak_shift_col_px'] == result['diagnostic_peak_shift_row_px'] == 0
    assert result['ambiguity_competitor_count'] > 0
    assert np.isfinite(result['peak_minus_best_nonadjacent'])
    assert result['status'] == 'proxy_candidate'


def test_global_competitor_catches_remote_equal_peak():
    surface = np.zeros((11, 11))
    surface[5, 5] = 1
    surface[5, 6] = .999  # same lobe, excluded
    surface[1, 1] = .99  # true alternative outside the local refinement
    second, count = rq1.coarse_competing_peak(surface, 5, 5)
    assert second == .99 and count == 112
    second, count = rq1.coarse_competing_peak(np.ones((3, 3)), 1, 1)
    assert count == 0 and np.isnan(second)


@pytest.mark.parametrize('factor_shape', [(110, 120), (160, 160), (256, 256)])
def test_periodic_remote_peaks_rejected_at_all_coarse_strides(factor_shape):
    _, xx = np.indices(factor_shape)
    a = 5 + np.sin(xx * np.pi / 4)
    valid = np.ones(a.shape, bool)
    result = rq1.correlation(a, a, valid, valid, valid, from_origin(0, 0, .6, .6),
                             max_shift_px=12, min_pixels=100, threshold_m=None)
    assert result['status'] == 'unsuitable'
    assert result['peak_minus_best_nonadjacent'] < .1


def test_missing_global_competitors_has_distinct_reason():
    rng = np.random.default_rng(2)
    a = 5 + rng.normal(size=(128, 128))
    valid = np.ones(a.shape, bool)
    # At stride two, radius two has only a coarse cross, all in the excluded 3x3.
    result = rq1.correlation(a, a, valid, valid, valid, from_origin(0, 0, .6, .6),
                             max_shift_px=2, min_pixels=10, threshold_m=None)
    assert result['ambiguity_competitor_count'] == 0
    assert np.isnan(result['peak_minus_best_nonadjacent'])
    assert result['status'] == 'unsuitable'
    assert result['reason'] == 'insufficient_competing_peak_support'
