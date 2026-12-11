"""Synthetic RQ1 audit tests; generated arrays are not Bucharest evidence."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import sys
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

path=Path(__file__).resolve().parents[1]/'13_analyze_rq1_offnadir_predictions.py'
spec=spec_from_file_location('rq1_script',path);rq1=module_from_spec(spec);sys.modules[spec.name]=rq1;spec.loader.exec_module(rq1)


def write_raster(path,data,*,nodata=-9999,description='canopy_height_m',tags=None):
 with rasterio.open(path,'w',driver='GTiff',width=data.shape[1],height=data.shape[0],count=1,dtype='float32',crs=32635,transform=from_origin(0,data.shape[0],.6,.6),nodata=nodata) as d:
  d.write(data.astype('float32'),1);d.set_band_description(1,description);d.update_tags(units='metres',**(tags or {}))


def test_prediction_validation_and_grid(tmp_path):
 image=tmp_path/'input.tif';pred=tmp_path/'pred.tif';data=np.ones((8,9),dtype='float32')
 write_raster(image,data,nodata=None)
 with rasterio.open(image,'r+') as d:d.update_tags()
 write_raster(pred,data,tags={'source_file':'input.tif','model':'facebook/dinov3-vitl16-chmv2-dpt-head','chip_size_px':'512','chip_overlap':'0.5','blend_window':'hann'})
 result=rq1.prediction_audit(pred,tmp_path,60)
 assert result['status']=='pass' and result['valid_fraction']==1


def test_area_vertical_common_valid_and_2022_minus_2021(tmp_path):
 a=np.arange(100,dtype='float32').reshape(10,10);b=a+2;b[0,0]=-9999
 p1=tmp_path/'a.tif';p2=tmp_path/'b.tif';write_raster(p1,a);write_raster(p2,b)
 with rasterio.open(p1) as d1,rasterio.open(p2) as d2:
  result=rq1.area_vertical('E01',box(0,4,6,10),d1,d2)
 assert result['common_valid_pixel_count']==99
 assert result['common_valid_fraction']==pytest.approx(99/100)
 assert result['mean_prediction_difference_2022_minus_2021_m']==pytest.approx(2)
 assert result['pixelwise_mae_m']==pytest.approx(2)
 assert result['pixelwise_rmse_m']==pytest.approx(2)


def test_cross_correlation_recovers_known_translation_sign():
 rng=np.random.default_rng(7);base=np.zeros((128,128),dtype=float)
 yy,xx=np.mgrid[:128,:128]
 for cx,cy,amp,sigma in [(30,40,8,5),(75,33,7,8),(90,90,9,6),(45,100,6,4)]:
  base+=amp*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*sigma*sigma))
 base+=rng.normal(0,.02,base.shape)
 # Content translated +3 columns (East) and -2 rows (North).
 target=np.roll(base,shift=(-2,3),axis=(0,1))
 valid=np.ones(base.shape,dtype=bool);valid[:12]=False;valid[-12:]=False;valid[:,:12]=False;valid[:,-12:]=False
 result=rq1.correlation(base,target,valid,valid,np.ones(base.shape,dtype=bool),from_origin(0,0,.6,.6),max_shift_px=8,threshold_m=.5,min_pixels=100)
 assert result['diagnostic_peak_shift_col_px']==3
 assert result['diagnostic_peak_shift_row_px']==-2
 assert result['proxy_peak_east_m']==pytest.approx(1.8,abs=.25)
 assert result['proxy_peak_north_m']==pytest.approx(1.2,abs=.25)


def test_cross_correlation_marks_flat_or_ambiguous_pattern_unsuitable():
 flat=np.full((96,96),5.0);valid=np.ones(flat.shape,dtype=bool)
 result=rq1.correlation(flat,flat,valid,valid,valid,from_origin(0,0,.6,.6),max_shift_px=8,threshold_m=2,min_pixels=50)
 assert result['status']=='unsuitable'


@pytest.mark.parametrize('value,expected',[(np.nan,'nonfinite_values'),(np.inf,'nonfinite_values'),(61,'outside_user_selected_height_review_bound')])
def test_prediction_rejects_invalid_values(tmp_path,value,expected):
 data=np.ones((8,9),dtype='float32');data[2,3]=value
 image=tmp_path/'input.tif';pred=tmp_path/'pred.tif';write_raster(image,np.ones_like(data))
 write_raster(pred,data,tags={'source_file':'input.tif','model':'facebook/dinov3-vitl16-chmv2-dpt-head','chip_size_px':'512','chip_overlap':'0.5','blend_window':'hann'})
 result=rq1.prediction_audit(pred,tmp_path,60)
 assert result['status']=='fail' and expected in result['failures']


def test_prediction_missing_description_and_grid_mismatch(tmp_path):
 a=tmp_path/'a.tif';b=tmp_path/'b.tif'
 write_raster(a,np.ones((8,8)));write_raster(b,np.ones((9,8)),description='wrong',tags={'source_file':'a.tif'})
 result=rq1.prediction_audit(b,tmp_path,60)
 assert 'description' in result['failures'] and 'source_grid_mismatch' in result['failures']
 with pytest.raises(ValueError,match='grids differ'):rq1.assert_common_grid([a,b])


def test_cloud_mask_exclusion_and_grid(tmp_path):
 mask=tmp_path/'mask.tif';pred=tmp_path/'pred.tif'
 cloud=np.zeros((8,8),dtype='float32');cloud[2,3]=1
 data=np.zeros_like(cloud);data[2,3]=-9999
 write_raster(mask,cloud);write_raster(pred,data)
 result=rq1.validate_cloud_mask(mask,pred)
 assert result['clouds_fully_nodata'] and result['excluded_pixels']==1
 data[2,3]=5;write_raster(pred,data)
 assert not rq1.validate_cloud_mask(mask,pred)['clouds_fully_nodata']
 write_raster(pred,np.zeros((9,8)))
 with pytest.raises(ValueError,match='grid'):rq1.validate_cloud_mask(mask,pred)


def test_area_extent_ids_crs_and_geometry():
 import geopandas as gpd
 from shapely.geometry import Polygon
 areas=gpd.GeoDataFrame({'area_id':['E01']},geometry=[box(0,0,2,2)],crs=32635)
 assert rq1.validate_area_layer(areas,{'E01'},(0,0,4,4))['features']==1
 with pytest.raises(ValueError,match='outside'):rq1.validate_area_layer(areas,{'E01'},(0,0,1,1))
 with pytest.raises(ValueError,match='Expected area IDs'):rq1.validate_area_layer(areas,{'E02'},(0,0,4,4))
 with pytest.raises(ValueError,match='CRS'):rq1.validate_area_layer(areas.to_crs(4326),{'E01'},(0,0,4,4))
 areas.geometry=[Polygon([(0,0),(2,2),(0,2),(2,0),(0,0)])]
 with pytest.raises(ValueError,match='Invalid area geometry'):rq1.validate_area_layer(areas,{'E01'},(0,0,4,4))


def test_window_encloses_fractional_bounds_and_no_overlap(tmp_path):
 p=tmp_path/'a.tif';write_raster(p,np.ones((10,10)))
 with rasterio.open(p) as ds:
  w=rq1.area_window(ds,box(.1,4.1,5.99,9.99))
  assert (w.col_off,w.row_off,w.width,w.height)==(0,0,10,10)
  with pytest.raises(ValueError,match='does not overlap'):rq1.area_vertical('E01',box(30,30,31,31),ds,ds)


def test_four_condition_common_support_ablation(tmp_path):
 p=tmp_path/'a.tif';q=tmp_path/'b.tif'
 a=np.ones((10,10),dtype='float32');b=a+3;b[2,2]=60
 write_raster(p,a);write_raster(q,b)
 support=np.ones_like(a,dtype=bool);support[2,2]=False
 with rasterio.open(p) as ds1,rasterio.open(q) as ds2:
  r=rq1.area_vertical('E01',box(0,4,6,10),ds1,ds2,extra_support=support)
 assert r['common_valid_pixel_count']==99
 assert r['p95_difference_2022_minus_2021_m']==pytest.approx(3)
 assert r['maximum_difference_of_area_maxima_2022_minus_2021_m']==pytest.approx(3)


def test_correlation_periodic_and_nodata_are_not_forced_estimates():
 yy,xx=np.mgrid[:96,:96];a=5+np.sin(xx*np.pi/4)
 valid=np.ones(a.shape,dtype=bool)
 r=rq1.correlation(a,a,valid,valid,valid,from_origin(0,0,.6,.6),max_shift_px=12,min_pixels=50)
 assert r['status']=='unsuitable'
 valid[:]=False
 r=rq1.correlation(a,a,valid,valid,np.ones_like(valid),from_origin(0,0,.6,.6),max_shift_px=12,min_pixels=50)
 assert r['status']=='unsuitable'
 assert 'insufficient' in r['reason']


def test_vegetation_support_required_at_both_positions():
 rng=np.random.default_rng(31);a=5+rng.normal(size=(64,64));v=np.ones(a.shape,bool)
 mask=np.zeros(a.shape,bool);mask[10:50,10:50]=True
 r=rq1.correlation(a,a,v,v,v,from_origin(0,0,.6,.6),max_shift_px=5,min_pixels=20,vegetation_ref=mask,vegetation_target=np.zeros_like(mask))
 assert r['status']=='unsuitable'
 assert r['support_pixels_max']==0


def test_mask_alignment_classes_and_nodata(tmp_path):
 p=tmp_path/'mask.tif';q=tmp_path/'prediction.tif'
 write_raster(q,np.ones((8,8)))
 with rasterio.open(p,'w',driver='GTiff',width=4,height=4,count=1,dtype='uint8',crs=32635,transform=from_origin(0,8,1.2,1.2),nodata=255) as d:
  a=np.ones((4,4),dtype='uint8');a[0,:]=[0,1,2,255];d.write(a,1);d.set_band_description(1,'tree_class');d.update_tags(CLASSES='0=no tree; 1=tree; 2=excluded (2022 cloud mask +/- 2 cells); 255=nodata')
 result=rq1.validate_vegetation_mask(p,q)
 assert result['scale_to_prediction_pixels']==[2,2]
 with rasterio.open(p) as mask,rasterio.open(q) as pred:
  aligned=rq1.read_aligned_vegetation_mask(mask,pred,rasterio.windows.Window(0,0,8,8))
 assert aligned[0,:].tolist()==[0,0,1,1,2,2,255,255]
 with rasterio.open(p,'r+') as d:d.update_tags(CLASSES='unknown')
 with pytest.raises(ValueError,match='class meanings'):rq1.validate_vegetation_mask(p,q)


MASK_TAGS={'CLASSES':'0=no tree; 1=tree; 2=excluded (2022 cloud mask +/- 2 cells); 255=nodata',
           'SOURCE':'Synthetic two-date screening mask; software test only','CREATED':'synthetic'}


def write_mask(path,data,*,crs=32635,transform=None):
 with rasterio.open(path,'w',driver='GTiff',width=data.shape[1],height=data.shape[0],count=1,dtype='uint8',crs=crs,transform=transform or from_origin(0,data.shape[0]*.6,.6,.6),nodata=255) as d:
  d.write(data.astype('uint8'),1);d.set_band_description(1,'tree_class');d.update_tags(**MASK_TAGS)


@pytest.mark.parametrize('kind,match',[('crs','CRS'),('shift','aligned'),('outside','overlap'),('rotated','north-up'),('unknown','undeclared')])
def test_mask_rejects_bad_spatial_or_class_contract(tmp_path,kind,match):
 p=tmp_path/'mask.tif';q=tmp_path/'pred.tif';write_raster(q,np.ones((8,8)))
 tr=from_origin(0,8,.6,.6);data=np.ones((8,8),dtype='uint8');crs=32635
 if kind=='crs':crs=4326
 if kind=='shift':tr=from_origin(.1,8,.6,.6)
 if kind=='outside':tr=from_origin(100,8,.6,.6)
 if kind=='rotated':tr=rasterio.Affine(.6,.1,0,0,-.6,8)
 if kind=='unknown':data[0,0]=3
 write_mask(p,data,crs=crs,transform=tr)
 with pytest.raises(ValueError,match=match):rq1.validate_vegetation_mask(p,q)


def test_mask_partial_coverage_and_outside_nodata(tmp_path):
 import geopandas as gpd
 p=tmp_path/'mask.tif';q=tmp_path/'pred.tif';write_raster(q,np.ones((8,8)))
 write_mask(p,np.ones((4,4),dtype='uint8'),transform=from_origin(0,8,.6,.6))
 areas=gpd.GeoDataFrame({'area_id':['E01','E07']},geometry=[box(0,6,2,8),box(3,3.2,4.8,5)],crs=32635)
 r=rq1.validate_vegetation_mask(p,q,areas)
 assert r['area_extent_checks'][0]['fully_within_mask_extent']
 assert not r['area_extent_checks'][1]['intersects_mask_extent']
 assert not r['mask_covers_prediction_extent']
 with rasterio.open(p) as mask,rasterio.open(q) as pred:
  aligned=rq1.read_aligned_vegetation_mask(mask,pred,rasterio.windows.Window(0,0,8,8))
 assert (aligned[:4,:4]==1).all()
 assert (aligned[4:]==255).all() and (aligned[:,4:]==255).all()


def test_vegetation_highpass_and_correlation_ignore_other_classes(monkeypatch):
 rng=np.random.default_rng(18);a=5+rng.normal(size=(64,64));valid=np.ones(a.shape,bool)
 mask=np.tile(np.array([0,1,2,255],dtype='uint8'),(64,16))
 observed=[];original=rq1._masked_highpass
 def record(values,support,radius=5):
  observed.append(support.copy());return original(values,support,radius)
 monkeypatch.setattr(rq1,'_masked_highpass',record)
 kw=dict(max_shift_px=5,min_pixels=20,threshold_m=None,vegetation_ref=mask,vegetation_target=mask)
 r1=rq1.correlation(a,a,valid,valid,valid,from_origin(0,0,.6,.6),**kw)
 altered=a.copy();altered[mask!=1]=1e8
 r2=rq1.correlation(altered,altered,valid,valid,valid,from_origin(0,0,.6,.6),**kw)
 assert all(np.array_equal(m,mask==1) for m in observed)
 assert r1['peak_correlation']==pytest.approx(r2['peak_correlation'])
 assert np.allclose(r1['surface'],r2['surface'],equal_nan=True)
 assert r1['valid_canopy_like_support_at_peak']==int((mask==1).sum())


def test_masked_known_shift_and_target_support():
 rng=np.random.default_rng(21);a=5+rng.normal(size=(64,64));b=np.roll(a,3,axis=1)
 valid=np.ones(a.shape,bool);mask=np.ones(a.shape,dtype='uint8');mask[:,:12]=0;mask[:,45:]=2
 r=rq1.correlation(a,b,valid,valid,valid,from_origin(0,0,.6,.6),max_shift_px=5,min_pixels=30,threshold_m=None,vegetation_ref=mask,vegetation_target=mask)
 assert r['diagnostic_peak_shift_col_px']==3
 assert r['diagnostic_peak_shift_row_px']==0
 assert r['valid_canopy_like_support_at_peak']==64*(45-12-3)
 # Exclude target-only prediction NoData and verify it cannot enter either support.
 b[:,20:25]=-9999
 r=rq1.correlation(a,b,valid,valid,valid,from_origin(0,0,.6,.6),max_shift_px=5,min_pixels=30,threshold_m=None,vegetation_ref=mask,vegetation_target=mask)
 assert r['diagnostic_peak_shift_col_px']==3
 assert r['valid_canopy_like_support_at_peak']<64*(45-12-3)


def test_vegetation_mask_does_not_rescue_periodic_ambiguity():
 yy,xx=np.mgrid[:64,:64];a=5+np.sin(xx*np.pi/4);valid=np.ones(a.shape,bool)
 r=rq1.correlation(a,a,valid,valid,valid,from_origin(0,0,.6,.6),max_shift_px=12,min_pixels=50,vegetation_ref=valid,vegetation_target=valid)
 assert r['status']=='unsuitable'


def test_masked_main_synthetic_end_to_end_preserves_vertical(tmp_path,monkeypatch):
 """Exercise CLI parsing, validation, warp, preprocessing, scoring and reports."""
 import geopandas as gpd
 import json,csv
 delivery=tmp_path/'delivery';delivery.mkdir();images=tmp_path/'images';images.mkdir()
 rng=np.random.default_rng(4);a=(5+rng.normal(size=(64,64))).astype('float32');b=a+2;b[5,5]=-9999
 tags={'source_file':'input.tif','model':'facebook/dinov3-vitl16-chmv2-dpt-head','chip_size_px':'512','chip_overlap':'0.5','blend_window':'hann'}
 write_raster(images/'input.tif',a)
 for k,name in rq1.FILES.items():write_raster(delivery/name,a if k.startswith('2021') else b,tags=tags)
 cloud=tmp_path/'cloud.tif';cm=np.zeros(a.shape);cm[5,5]=1;write_raster(cloud,cm)
 mask=tmp_path/'mask.tif';classes=np.ones(a.shape,dtype='uint8');classes[:,:8]=0;classes[:,8:12]=2;classes[:,12:16]=255
 write_mask(mask,classes,transform=from_origin(0,64,.6,.6))
 areas=tmp_path/'areas.geojson';gpd.GeoDataFrame({'area_id':[f'E{i:02d}' for i in range(1,8)]},geometry=[box(0,25.6,38.4,64)]*7,crs=32635).to_file(areas,driver='GeoJSON')
 metadata=tmp_path/'meta.csv'
 metadata.write_text('scene_id,incidence_deg,off_nadir_deg,sat_azimuth_deg\nkompsat_east_20210729,15.44,14.21,193.54\nkompsat_east_20220719,26.74,24.53,261.63\n')
 calls=[];original=rq1.correlation
 def capture(*args,**kwargs):
  calls.append(kwargs);return original(*args,**kwargs)
 monkeypatch.setattr(rq1,'correlation',capture)
 common=['--delivery-dir',str(delivery),'--image-dir',str(images),'--areas',str(areas),'--metadata',str(metadata),'--cloud-mask',str(cloud),'--max-shift-m','3','--min-correlation-pixels','20']
 unmasked=tmp_path/'unmasked';masked=tmp_path/'masked';horizontal=tmp_path/'horizontal'
 assert rq1.main(common+['--output-dir',str(unmasked)])==0
 assert rq1.main(common+['--vegetation-mask',str(mask),'--output-dir',str(masked),'--baseline-horizontal',str(unmasked/'horizontal_displacement_exploratory.csv')])==0
 for name in ['vertical_comparison_picf.csv','vertical_comparison_raw8.csv','picf_ablation_by_area.csv','common_valid_coverage.csv']:
  assert (unmasked/name).read_bytes()==(masked/name).read_bytes()
 assert all(c['vegetation_ref'] is not None and np.array_equal(c['vegetation_ref'],c['vegetation_target']) for c in calls[7:])
 validation=json.loads((masked/'vegetation_mask_validation.json').read_text())
 assert validation['class_counts']=={'0':512,'1':3072,'2':256,'255':256}
 coverage=list(csv.DictReader((masked/'vegetation_mask_coverage.csv').open()))
 assert len(coverage)==7 and int(coverage[0]['vegetation_pixels_in_area'])==3072
 assert (masked/'horizontal_comparison_with_previous.csv').is_file()
 # Horizontal-only path must never call the vertical computation.
 monkeypatch.setattr(rq1,'area_vertical',lambda *a,**kw:pytest.fail('vertical calculation in horizontal-only mode'))
 assert rq1.main(common+['--vegetation-mask',str(mask),'--horizontal-only','--output-dir',str(horizontal)])==0
 assert not (horizontal/'vertical_comparison_picf.csv').exists()
 assert len(json.loads((horizontal/'rq1_summary.json').read_text())['horizontal_diagnostics'])==7
