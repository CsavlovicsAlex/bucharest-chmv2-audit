"""Synthetic RQ3 integration; these values are never Bucharest findings."""
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location('rq3_runner', SOURCE/'14_analyze_rq3_negative_controls.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_rq3_common_support_end_to_end(tmp_path):
    controls = tmp_path/'controls'/'threshold_0p2'
    controls.mkdir(parents=True)
    for zone, name, geometry in [('zone1','zone1_pure_builtup.geojson',box(0,0,2,2)),
                                 ('zone2','zone2_canopy_spillover.geojson',box(2,0,4,2))]:
        gpd.GeoDataFrame({'zone':[zone], 'coverage_status':['verified_present'], 'ndvi_threshold':[0.2]},geometry=[geometry],crs='EPSG:32635').to_file(controls/name)
    (controls.parent/'vegetation_protocol.json').write_text(json.dumps({
        'buffer_m':15, 'thresholds':[0.2], 'model_predictions_used_for_selection':False}))
    profile = dict(driver='GTiff', width=4,height=2,count=1,dtype='float32',crs='EPSG:32635',transform=from_origin(0,2,1,1),nodata=-9999)
    paths = []
    for date, values in [('20210729', [[-1,1,2,3],[2,3,4,5]]), ('20220719',[[-9999,2,3,4],[3,4,5,6]])]:
        path = tmp_path/f'kompsat_east_{date}_0p60m_picf_chmv2.tif'
        with rasterio.open(path,'w',**profile) as ds:
            ds.write(np.array(values,dtype='float32'),1)
            ds.set_band_description(1,'canopy_height_m')
            ds.update_tags(units='metres')
        paths.append(path)
    cloud = tmp_path/'cloud.tif'
    with rasterio.open(cloud,'w',**{**profile,'dtype':'uint8','nodata':None}) as ds:
        ds.write(np.zeros((2,4),dtype='uint8'),1)
    out = tmp_path/'out'
    assert runner.main(['--controls-dir',str(controls.parent),'--ndvi-thresholds','0.2',
                        '--predictions',*map(str,paths),'--cloud-mask',str(cloud),'--output-dir',str(out)]) == 0
    rows = pd.read_csv(out/'pooled_control_statistics.csv')
    assert len(rows) == 4
    assert (rows[rows.zone == 'zone1'].valid_pixel_count == 3).all()
    assert rows[(rows.zone=='zone1') & rows.prediction_id.str.contains('20210729')].iloc[0].mean_m == 2
    changes = pd.read_csv(out/'paired_date_changes.csv')
    assert len(changes) == 2
    assert (out/'threshold_sensitivity.png').exists()
    assert json.loads((out/'provenance.json').read_text())['independence'].startswith('OSM')
