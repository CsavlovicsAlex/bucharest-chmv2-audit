"""Synthetic optical reference tests; no Bucharest findings."""
import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

spec = importlib.util.spec_from_file_location('rq3veg', Path(__file__).parents[1]/'prepare_rq3_vegetation.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


def test_radiance_not_dn_and_no_clipping():
    values, valid = m.radiance_ndvi(np.array([10, 1]), np.array([10, 1]),
        {'Red': {'gain': 1, 'offset': -2}, 'NIR': {'gain': 2, 'offset': -3}})
    assert valid.tolist() == [True, False]
    assert values[0] == pytest.approx(9/25)
    assert np.isnan(values[1])


@pytest.mark.parametrize('distance,zone', [(15, 'zone2'), (14, 'zone2'), (16, 'zone1'), (0, 'zone2')])
def test_exact_cell_edge_boundary(distance, zone):
    veg = np.zeros((80, 80), dtype=bool)
    veg[39, 40] = True  # cell box 40,40,41,41
    valid = np.ones_like(veg)
    geometry = box(41+distance, 40, 42+distance, 41)
    out = m.classify_neighborhood(geometry, veg, valid, from_origin(0,80,1,1), 15)
    assert out['zone'] == zone
    assert out['distance_m'] == (None if distance > 15 else distance)


def test_unknown_cloud_and_absence():
    veg = np.zeros((80,80), dtype=bool)
    valid = np.ones_like(veg)
    geometry = box(40,40,41,41)
    out = m.classify_neighborhood(geometry, veg, valid, from_origin(0,80,1,1), 15)
    assert out['zone'] == 'zone1'
    assert out['distance_m'] is None and out['distance_lower_bound_m'] == 15
    valid[39,40] = False
    assert m.classify_neighborhood(geometry, veg, valid, from_origin(0,80,1,1), 15)['zone'] == 'unknown'
    assert m.classify_neighborhood(geometry, veg, np.ones_like(valid), from_origin(0,80,1,1), 15, False)['zone'] == 'unknown'


def write_scene(path, *, transform=None, cloud=False):
    with rasterio.open(path, 'w', driver='GTiff', width=80, height=80,
                       count=1 if cloud else 4, dtype='uint16', crs='EPSG:32635',
                       transform=transform or from_origin(0,80,1,1), nodata=None if cloud else 0) as ds:
        if cloud:
            ds.write(np.zeros((80,80), dtype='uint16'), 1)
        else:
            for band, desc in enumerate(('red','green','blue','nir'), 1):
                ds.write(np.ones((80,80), dtype='uint16')*10, band)
                ds.set_band_description(band, desc)
            ds.update_tags(scene_id=path.stem)


def test_feature_pipeline_and_grid_rejection(tmp_path):
    paths = [tmp_path/'one.tif', tmp_path/'two.tif']
    mask = tmp_path/'cloud.tif'
    for p in paths:
        write_scene(p)
    write_scene(mask, cloud=True)
    calibration = {'Red': {'gain': 1,'offset': 0}, 'NIR': {'gain': 1, 'offset': 0}}
    metadata = {'scenes': {p.stem: {'radiance_calibration': calibration} for p in paths}}
    frame = gpd.GeoDataFrame({'source_id':['a']}, geometry=[box(40,40,41,41)], crs='EPSG:32635')
    frames, manifest = m.classify_features(frame, paths, mask, metadata, [.2, -.1], 15, 'EPSG:32635')
    assert frames[.2].zone.tolist() == ['zone1']
    assert frames[-.1].zone.tolist() == ['zone2']
    assert not manifest['model_predictions_used_for_selection']
    write_scene(mask, transform=from_origin(1,80,1,1), cloud=True)
    with pytest.raises(ValueError, match='grid mismatch'):
        m.classify_features(frame, paths, mask, metadata, [.2], 15, 'EPSG:32635')


def test_empty_and_invalid_thresholds(tmp_path):
    empty = gpd.GeoDataFrame({'source_id': []}, geometry=[], crs='EPSG:32635')
    with pytest.raises(ValueError, match='at least one polygon'):
        m.classify_features(empty, [], tmp_path/'missing', {}, [.2], 15, 'EPSG:32635')
    frame = gpd.GeoDataFrame({'source_id':['a']}, geometry=[box(0,0,1,1)], crs='EPSG:32635')
    with pytest.raises(ValueError, match='thresholds'):
        m.classify_features(frame, [], tmp_path/'missing', {}, [float('nan')], 15, 'EPSG:32635')


def test_nodata_and_outside_are_unknown(tmp_path):
    paths = [tmp_path/'one.tif', tmp_path/'two.tif']
    mask = tmp_path/'cloud.tif'
    for p in paths:
        write_scene(p)
    write_scene(mask, cloud=True)
    with rasterio.open(paths[1], 'r+') as ds:
        a = ds.read(4)
        a[39,40] = 0
        ds.write(a, 4)
    calibration = {'Red': {'gain': 1,'offset': 0}, 'NIR': {'gain': 1, 'offset': 0}}
    metadata = {'scenes': {p.stem: {'radiance_calibration': calibration} for p in paths}}
    frame = gpd.GeoDataFrame({'source_id':['a', 'b']}, geometry=[box(40,40,41,41), box(100,100,101,101)], crs='EPSG:32635')
    frames, _ = m.classify_features(frame, paths, mask, metadata, [.2], 15, 'EPSG:32635')
    assert frames[.2].zone.tolist() == ['unknown', 'unknown']
    assert frames[.2].iloc[0].invalid_neighborhood_pixel_count == 1
    with pytest.raises(ValueError, match='CRS'):
        m.classify_features(frame, paths, mask, metadata, [.2], 15, 'EPSG:32634')
