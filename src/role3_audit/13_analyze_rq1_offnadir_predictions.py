"""Validate and analyze paired East CHMv2 predictions for RQ1.

Horizontal estimates are exploratory predicted-canopy-pattern correlations.
Area polygons and predicted-height thresholds do not precisely isolate vegetation;
only clear, reviewed peaks can support an area-level displacement interpretation.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, logging, math
from pathlib import Path
from typing import Any
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import reproject
from rasterio.windows import from_bounds, Window
from shapely.geometry import box as geometry_box
import yaml

ROOT=Path(__file__).resolve().parents[2]
LOG=logging.getLogger("rq1_offnadir")
FILES={
 "2021_picf":"kompsat_east_20210729_0p60m_picf_chmv2.tif",
 "2022_picf":"kompsat_east_20220719_0p60m_picf_chmv2.tif",
 "2021_raw8":"kompsat_east_20210729_0p60m_raw8_chmv2.tif",
 "2022_raw8":"kompsat_east_20220719_0p60m_raw8_chmv2.tif",
}
MASK_CLASSES={0: "no_tree", 1: "tree", 2: "excluded_cloud_or_shadow", 255: "nodata"}


def sha256(path:Path)->str:
 d=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):d.update(b)
 return d.hexdigest()


def prediction_audit(path:Path, image_dir:Path, max_height:float)->dict:
 failures=[];source=None;grid=None;grid_reference_kind='exact_inference_input';valid=nodata=bad=under=over=0;vmin=float('inf');vmax=float('-inf');
 with rasterio.open(path) as ds:
  tags=ds.tags();source=tags.get('source_file','').replace('_picf_chmv2','_picf').replace('_raw8_chmv2','_raw8')
  image=image_dir/source if source else None
  if image is not None and not image.is_file():
   # Role 2 logs name PICF/raw8 inference inputs; the original co-registered
   # image has the same exact analysis grid and is the local grid reference.
   fallback=source.replace('_picf.tif','.tif').replace('_raw8.tif','.tif')
   if (image_dir/fallback).is_file():
    image=image_dir/fallback;grid_reference_kind='original_role1_grid_only_inference_input_unavailable'
  if image is None or not image.is_file(): failures.append('source_image_missing')
  else:
   with rasterio.open(image) as im:
    grid=(ds.crs==im.crs and ds.transform==im.transform and (ds.width,ds.height)==(im.width,im.height))
   if not grid:failures.append('source_grid_mismatch')
  checks={'single_band':ds.count==1,'float32':ds.dtypes==('float32',),'crs_epsg32635':ds.crs==rasterio.crs.CRS.from_epsg(32635),
   'nodata_minus9999':ds.nodata==-9999,'description':ds.descriptions[0]=='canopy_height_m',
   'units_metres':tags.get('units','').casefold() in {'metres','metre','meters','meter','m'},
   'model_tag':tags.get('model')=='facebook/dinov3-vitl16-chmv2-dpt-head',
   'chip_512':tags.get('chip_size_px')=='512','overlap_50pct':tags.get('chip_overlap')=='0.5','hann':tags.get('blend_window')=='hann'}
  failures.extend(k for k,v in checks.items() if not v)
  for _,w in ds.block_windows(1):
   a=ds.read(1,window=w,masked=False); validmask=ds.read_masks(1,window=w)>0
   bad+=int((~np.isfinite(a)).sum()); nodata+=int((a==-9999).sum())
   m=validmask & np.isfinite(a) & (a!=-9999); x=a[m]
   valid+=x.size
   if x.size:
    vmin=min(vmin,float(x.min()));vmax=max(vmax,float(x.max()))
    under+=int((x<0).sum());over+=int((x>max_height).sum())
  n=ds.width*ds.height
  if bad:failures.append('nonfinite_values')
  if not valid:failures.append('no_valid_values')
  if under or over:failures.append('outside_user_selected_height_review_bound')
  return {'file':path.name,'sha256':sha256(path),'status':'pass' if not failures else 'fail',
   'failures':failures,'source_image':str(image.resolve()) if image and image.exists() else str(image),
   'grid_matches_source':grid,'grid_reference_kind':grid_reference_kind,
   'shape':[ds.height,ds.width],'transform':list(ds.transform),'crs':str(ds.crs),'bands':ds.count,
   'dtype':ds.dtypes,'nodata':ds.nodata,'description':ds.descriptions,'tags':tags,
   'valid_pixels':valid,'valid_fraction':valid/n,'nodata_pixels':nodata,'nodata_fraction':nodata/n,
   'nonfinite_pixels':bad,'min_m':vmin if valid else None,'max_m':vmax if valid else None,
   'below_zero_count':under,'above_bound_count':over}


def assert_common_grid(paths:list[Path])->dict:
 with rasterio.open(paths[0]) as first:
  base=(first.crs,first.transform,first.width,first.height)
  for p in paths[1:]:
   with rasterio.open(p) as ds:
    if (ds.crs,ds.transform,ds.width,ds.height)!=base:raise ValueError(f'RQ1 prediction grids differ: {p}')
  return {'crs':str(first.crs),'transform':list(first.transform),'width':first.width,'height':first.height,'pixel_size_m':list(first.res)}


def validate_vegetation_mask(mask_path:Path, prediction_path:Path, areas=None)->dict:
 """Validate the delivered categorical mask and its relation to the prediction grid.

 The mask's class meanings are accepted only when they are declared by the
 GeoTIFF metadata (and are corroborated by the delivered sidecar markdown).
 No class value is inferred from frequency or from a filename.
 """
 with rasterio.open(mask_path) as mask, rasterio.open(prediction_path) as pred:
  if mask.count != 1: raise ValueError("Vegetation mask must contain exactly one band")
  if mask.crs != pred.crs: raise ValueError(f"Vegetation mask CRS {mask.crs} does not match prediction CRS {pred.crs}")
  if mask.dtypes[0] != "uint8": raise ValueError("Vegetation mask must be uint8 categorical data")
  if mask.nodata != 255: raise ValueError("Vegetation mask NoData must be 255")
  if mask.descriptions[0] != "tree_class": raise ValueError("Vegetation mask band must be described as tree_class")
  declared=mask.tags().get("CLASSES", "").casefold().replace(" ", "")
  expected=("0=notree", "1=tree", "2=excluded(2022cloudmask+/-2cells)", "255=nodata")
  if not all(item in declared for item in expected):
   raise ValueError("Vegetation mask class meanings are not fully declared by CLASSES metadata")
  counts={int(v):int(n) for v,n in zip(*[x.tolist() for x in np.unique(mask.read(1),return_counts=True)])}
  unknown=sorted(set(counts)-set(MASK_CLASSES))
  if unknown: raise ValueError(f"Vegetation mask contains undeclared class values: {unknown}")
  if mask.crs is None or pred.crs is None: raise ValueError("Mask and prediction CRS must be declared")
  for ds in (mask,pred):
   t=ds.transform
   if not np.isfinite(list(t)).all() or t.a<=0 or t.e>=0 or t.b!=0 or t.d!=0:
    raise ValueError("Mask and prediction require finite north-up transforms")
  if not geometry_box(*mask.bounds).intersects(geometry_box(*pred.bounds)):
   raise ValueError("Vegetation mask does not overlap predictions")
  sx,sy=mask.res;px,py=pred.res
  ratio_x=sx/px;ratio_y=sy/py
  origin_col=(mask.transform.c-pred.transform.c)/px
  origin_row=(pred.transform.f-mask.transform.f)/py
  grid_aligned=(abs(ratio_x-round(ratio_x))<1e-6 and abs(ratio_y-round(ratio_y))<1e-6 and
                abs(origin_col-round(origin_col))<1e-6 and abs(origin_row-round(origin_row))<1e-6)
  if not grid_aligned:
   raise ValueError("Vegetation mask is not aligned to the prediction grid at an integer-pixel offset/scale")
  area_reports=[]
  if areas is not None:
   for _,row in areas.iterrows():
    geom=row.geometry
    area_reports.append({"area_id":row.area_id,
      "intersects_mask_extent":geometry_box(*mask.bounds).intersects(geom),
      "fully_within_mask_extent":geometry_box(*mask.bounds).covers(geom)})
  sidecar=mask_path.with_suffix(".md")
  return {"path":str(mask_path.resolve()),"sidecar_path":str(sidecar.resolve()) if sidecar.is_file() else None,
   "sha256":sha256(mask_path),"sidecar_sha256":sha256(sidecar) if sidecar.is_file() else None,
   "sidecar_text":sidecar.read_text() if sidecar.is_file() else None,
   "alignment_method":"nearest-neighbour per analysis window; prediction grid unchanged",
   "sidecar_present":sidecar.is_file(),"crs":str(mask.crs),"shape":[mask.height,mask.width],
   "resolution_m":[float(sx),float(sy)],"transform":list(mask.transform),"bounds":list(mask.bounds),
   "dtype":mask.dtypes[0],"nodata":mask.nodata,"description":mask.descriptions[0],
   "classes":MASK_CLASSES,"class_counts":counts,"tags":mask.tags(),"integer_aligned_to_prediction_grid":grid_aligned,
   "scale_to_prediction_pixels":[ratio_x,ratio_y],"origin_offset_prediction_pixels":[origin_col,origin_row],
   "mask_covers_prediction_extent":geometry_box(*mask.bounds).covers(geometry_box(*pred.bounds)),"area_extent_checks":area_reports,
   "source_note":mask.tags().get("SOURCE"),"created":mask.tags().get("CREATED")}


def read_aligned_vegetation_mask(mask_ds, target_ds, window:Window)->np.ndarray:
 """Read a categorical mask on a target prediction window using nearest-neighbour."""
 shape=(int(window.height),int(window.width))
 if shape[0] <= 0 or shape[1] <= 0: return np.empty(shape,dtype=np.uint8)
 out=np.full(shape,255,dtype=np.uint8)
 reproject(source=rasterio.band(mask_ds,1),destination=out,
  src_transform=mask_ds.transform,src_crs=mask_ds.crs,src_nodata=255,
  dst_transform=target_ds.window_transform(window),dst_crs=target_ds.crs,dst_nodata=255,
  resampling=Resampling.nearest)
 return out


def area_window(ds, geom)->Window:
 """Enclose the complete polygon bounds, clipped to the raster extent."""
 window=from_bounds(*geom.bounds,transform=ds.transform)
 r0=max(0,math.floor(window.row_off));c0=max(0,math.floor(window.col_off))
 r1=min(ds.height,math.ceil(window.row_off+window.height));c1=min(ds.width,math.ceil(window.col_off+window.width))
 return Window(c0,r0,max(0,c1-c0),max(0,r1-r0))


def _read_area(ds, geom)->tuple[np.ndarray,np.ndarray,tuple[int,int]]:
 w=area_window(ds,geom);r0=int(w.row_off);c0=int(w.col_off)
 r1=r0+int(w.height);c1=c0+int(w.width)
 if r1<=r0 or c1<=c0:return np.empty((0,0),np.float32),np.empty((0,0),bool),(r0,c0)
 w=Window(c0,r0,c1-c0,r1-r0);a=ds.read(1,window=w,masked=False)
 inside=geometry_mask([geom.__geo_interface__],out_shape=a.shape,transform=ds.window_transform(w),invert=True)
 valid=(ds.read_masks(1,window=w)>0)&np.isfinite(a)&(a!=-9999)
 return a,inside&valid,(r0,c0)


def area_vertical(area_id:str,geom,ds21,ds22,extra_support=None)->dict:
 a,va,_=_read_area(ds21,geom);b,vb,_=_read_area(ds22,geom)
 if a.shape!=b.shape:raise ValueError('Common grid area windows differ')
 # The masks returned include area geometry; count in-area pixels by independent polygon rasterization.
 if not a.size:
  raise ValueError(f'Area {area_id} does not overlap prediction extent')
 w=area_window(ds21,geom)
 inside=geometry_mask([geom.__geo_interface__],out_shape=a.shape,transform=ds21.window_transform(w),invert=True)
 common=va&vb&inside
 if extra_support is not None:common &= extra_support
 n=int(common.sum());den=int(inside.sum())
 x=a[common].astype(np.float64);y=b[common].astype(np.float64);d=y-x
 out={'area_id':area_id,'area_pixel_count':den,'common_valid_pixel_count':n,'common_valid_fraction':n/den if den else 0,
  '2021_median_m':float(np.median(x)) if n else None,'2022_median_m':float(np.median(y)) if n else None,
  '2021_mean_m':float(x.mean()) if n else None,'2022_mean_m':float(y.mean()) if n else None,
  '2021_p95_m':float(np.percentile(x,95)) if n else None,'2022_p95_m':float(np.percentile(y,95)) if n else None,
  '2021_max_m':float(x.max()) if n else None,'2022_max_m':float(y.max()) if n else None,
  'p95_difference_2022_minus_2021_m':float(np.percentile(y,95)-np.percentile(x,95)) if n else None,
  'maximum_difference_of_area_maxima_2022_minus_2021_m':float(y.max()-x.max()) if n else None,
  'mean_prediction_difference_2022_minus_2021_m':float(d.mean()) if n else None,
  'median_prediction_difference_2022_minus_2021_m':float(np.median(d)) if n else None,
  'pixelwise_bias_2022_minus_2021_m':float(d.mean()) if n else None,
  'pixelwise_mae_m':float(np.abs(d).mean()) if n else None,
  'pixelwise_rmse_m':float(np.sqrt(np.mean(d*d))) if n else None,
  'max_absolute_pixel_difference_m':float(np.abs(d).max()) if n else None}
 return out


def _box_mean(array: np.ndarray, radius: int = 5) -> np.ndarray:
 """Small-window broad-background estimate using a padded integral image."""
 padded=np.pad(array,((radius,radius),(radius,radius)),mode="edge")
 integral=np.pad(padded,((1,0),(1,0))).cumsum(axis=0,dtype=np.float64).cumsum(axis=1,dtype=np.float64)
 size=2*radius+1
 return (integral[size:,size:]-integral[:-size,size:]-integral[size:,:-size]+integral[:-size,:-size])/(size*size)


def _parabola(left,center,right):
 den=left-2*center+right
 return 0.5*(left-right)/den if den<0 and den!=0 else 0.0


def _masked_highpass(values: np.ndarray, valid: np.ndarray, radius: int = 5) -> np.ndarray:
 weights=valid.astype(float)
 numer=_box_mean(np.where(valid,values,0).astype(float),radius)
 denom=_box_mean(weights,radius)
 baseline=np.divide(numer,denom,out=np.zeros_like(numer),where=denom>0)
 return values.astype(float)-baseline


def coarse_competing_peak(surface: np.ndarray, peak_row: int, peak_col: int) -> tuple[float, int]:
 """Best finite competitor across the full search, outside the coarse 3x3 peak neighbourhood.

 This uses the same exclusion as PSR. An empty competitor set is unavailable,
 not evidence of an unambiguous peak. Returned count is search cells, not samples.
 """
 candidates = surface.copy()
 candidates[max(0,peak_row-1):peak_row+2,max(0,peak_col-1):peak_col+2] = np.nan
 values = candidates[np.isfinite(candidates)]
 return (float(values.max()), int(values.size)) if values.size else (float('nan'), 0)


def correlation(reference:np.ndarray,target:np.ndarray,valid_ref:np.ndarray,valid_target:np.ndarray,
                polygon:np.ndarray,transform, *,max_shift_px:int=50,threshold_m:float|None=2.0,
                min_pixels:int=1000,vegetation_ref:np.ndarray|None=None,
                vegetation_target:np.ndarray|None=None)->dict:
 """Search target shift relative to reference, grid col/row, after local detrending.

 Pixels <= threshold are excluded as low canopy-like signal. This is not an
 independent vegetation mask; callers must label results exploratory if one is absent.
 """
 if reference.shape!=target.shape or reference.shape!=polygon.shape:raise ValueError('Correlation arrays/mask must align')
 if vegetation_ref is not None or vegetation_target is not None:
  if vegetation_ref is None or vegetation_target is None or vegetation_ref.shape!=reference.shape or vegetation_target.shape!=target.shape:
   raise ValueError('Reference and target vegetation masks must both align with predictions')
 if min(reference.shape)<max_shift_px*2+8:return {'status':'unsuitable','reason':'area_too_small_for_search'}
 v1=valid_ref&valid_target&polygon&np.isfinite(reference)&np.isfinite(target)&(reference!=-9999)&(target!=-9999)
 v2=v1.copy()
 if vegetation_ref is not None:
  v1 &= vegetation_ref==1
  v2 &= vegetation_target==1
 # Vegetation-only local means prevent roofs/roads from affecting the background.
 f1=_masked_highpass(reference,v1);f2=_masked_highpass(target,v2)
 c1=np.ones(reference.shape,bool) if threshold_m is None else reference>=threshold_m;c2=np.ones(target.shape,bool) if threshold_m is None else target>=threshold_m
 h,w=reference.shape;factor=4 if min(h,w)>=256 else (2 if min(h,w)>=128 else 1)
 def score(dx,dy,step=1):
  ys=np.arange(0,h,step);xs=np.arange(0,w,step)
  # Sample coordinates on a common decimated grid. Candidate shifts are grid pixels.
  dy0=dy/step;dx0=dx/step
  if not float(dy0).is_integer() or not float(dx0).is_integer():return float('nan'),0
  if math.hypot(dx*abs(transform.a),dy*abs(transform.e))>max_shift_px*abs(transform.a)+1e-9:return float('nan'),0
  dy0=int(dy0);dx0=int(dx0)
  ry0=max(0,-dy0);ry1=min(len(ys),len(ys)-dy0);rx0=max(0,-dx0);rx1=min(len(xs),len(xs)-dx0)
  if ry1<=ry0 or rx1<=rx0:return float('nan'),0
  ry=ys[ry0:ry1];rx=xs[rx0:rx1];ty=ys[ry0+dy0:ry1+dy0];tx=xs[rx0+dx0:rx1+dx0]
  m=v1[np.ix_(ry,rx)]&v2[np.ix_(ty,tx)]&(c1[np.ix_(ry,rx)]|c2[np.ix_(ty,tx)])
  if vegetation_ref is not None:
   # The reference mask is evaluated at source positions and the same
   # geospatial mask is evaluated at the shifted target positions.
   m &= (vegetation_ref[np.ix_(ry,rx)]==1) & (vegetation_target[np.ix_(ty,tx)]==1)
  n=int(m.sum())
  if n<min_pixels:return float('nan'),n
  x=f1[np.ix_(ry,rx)][m];y=f2[np.ix_(ty,tx)][m];x=x-x.mean();y=y-y.mean();den=np.linalg.norm(x)*np.linalg.norm(y)
  return (float(np.dot(x,y)/den),n) if den>1e-8 else (float('nan'),n)
 coarse_radius=int(math.ceil(max_shift_px/factor));surface=np.full((2*coarse_radius+1,2*coarse_radius+1),np.nan);support=np.zeros(surface.shape,dtype=np.int32)
 for iy,dyc in enumerate(range(-coarse_radius,coarse_radius+1)):
  for ix,dxc in enumerate(range(-coarse_radius,coarse_radius+1)):
   value,n=score(dxc*factor,dyc*factor,step=factor);surface[iy,ix]=value;support[iy,ix]=n
 if not np.isfinite(surface).any():return {'status':'unsuitable','reason':'insufficient_texture_or_valid_canopy_support','support_pixels_max':int(support.max())}
 cy,cx=np.unravel_index(np.nanargmax(surface),surface.shape);coarse_dx=(cx-coarse_radius)*factor;coarse_dy=(cy-coarse_radius)*factor
 # Refine at native pixels near the coarse peak; retain the coarser surface for diagnostics.
 fine=[]
 for dy in range(max(-max_shift_px,coarse_dy-factor),min(max_shift_px,coarse_dy+factor)+1):
  for dx in range(max(-max_shift_px,coarse_dx-factor),min(max_shift_px,coarse_dx+factor)+1):
   value,n=score(dx,dy,step=1)
   if np.isfinite(value):fine.append((value,dx,dy,n))
 if not fine:return {'status':'unsuitable','reason':'native_resolution_refinement_has_insufficient_support'}
 peak,dx,dy,npeak=max(fine,key=lambda r:r[0]);
 coarse_sidelobes=surface.copy();coarse_sidelobes[max(0,cy-1):cy+2,max(0,cx-1):cx+2]=np.nan
 side=coarse_sidelobes[np.isfinite(coarse_sidelobes)]
 side_mean=float(side.mean()) if side.size else float('nan');side_sd=float(side.std()) if side.size else float('nan')
 psr=(peak-side_mean)/side_sd if side_sd>1e-12 else float('inf')
 lookup={(x,y):v for v,x,y,_ in fine}
 subdx=dx+(_parabola(lookup.get((dx-1,dy),float('nan')),peak,lookup.get((dx+1,dy),float('nan'))) if np.isfinite([lookup.get((dx-1,dy),np.nan),lookup.get((dx+1,dy),np.nan)]).all() else 0)
 subdy=dy+(_parabola(lookup.get((dx,dy-1),float('nan')),peak,lookup.get((dx,dy+1),float('nan'))) if np.isfinite([lookup.get((dx,dy-1),np.nan),lookup.get((dx,dy+1),np.nan)]).all() else 0)
 east=float(transform.a*subdx+transform.b*subdy);north=float(transform.d*subdx+transform.e*subdy)
 # Fine candidates only cover the winning lobe (3x3 when factor=1). Use
 # the full coarse search for competing peaks rather than this local window.
 second,competitor_count=coarse_competing_peak(surface,cy,cx);margin=peak-second
 edge=math.hypot(dx,dy)>=max_shift_px-1
 quality_ok=peak>=.20 and psr>=3 and margin>=.10 and not edge
 status='proxy_candidate' if quality_ok else 'unsuitable'
 reason='peak_at_search_boundary' if edge else ('insufficient_competing_peak_support' if not competitor_count else ('weak_or_ambiguous_peak' if not quality_ok else None))
 return {'status':status,'reason':reason,'diagnostic_peak_shift_col_px':dx,'diagnostic_peak_shift_row_px':dy,
  'proxy_peak_east_m':east,'proxy_peak_north_m':north,'proxy_peak_magnitude_m':math.hypot(east,north),
  'proxy_peak_bearing_deg':math.degrees(math.atan2(east,north))%360,
  'peak_correlation':float(peak),'peak_to_sidelobe_ratio':psr,'peak_minus_best_nonadjacent':margin,'ambiguity_margin_threshold':0.10,
  'ambiguity_competitor_scope':'full_coarse_surface_outside_coarse_peak_3x3',
  'ambiguity_competitor_count':competitor_count,'best_competing_coarse_correlation':second,
  'ambiguity_exclusion_halfwidth_px':factor,'local_refinement_halfwidth_px':factor,
  'valid_canopy_like_support_at_peak':int(npeak),'coarse_surface_pixel_stride':factor,
  'search_radius_m':max_shift_px*abs(transform.a),'search_boundary_hit':edge,'surface':surface.tolist()}


def validate_cloud_mask(mask_path:Path,prediction_path:Path)->dict:
 """Validate mask grid and confirm masked cloud pixels are prediction NoData."""
 with rasterio.open(mask_path) as mask,rasterio.open(prediction_path) as pred:
  match=(mask.count==1 and mask.crs==pred.crs and mask.transform==pred.transform and mask.shape==pred.shape)
  if not match:raise ValueError('2022 cloud mask does not match prediction grid')
  n=excluded=under_cloud=0
  for _,w in mask.block_windows(1):
   cm=mask.read(1,window=w);pr=pred.read(1,window=w,masked=False);n+=cm.size
   if not np.isin(cm,[0,1]).all():raise ValueError('Cloud mask values must be 0/1')
   excluded+=int((cm==1).sum());under_cloud+=int(((cm==1)&(pr!=-9999)).sum())
  return {'path':str(mask_path.resolve()),'present':True,'grid_match':True,'excluded_pixels':excluded,
   'excluded_fraction':excluded/n,'prediction_valid_under_cloud_pixels':under_cloud,'clouds_fully_nodata':under_cloud==0}


def validate_area_layer(areas,expected_ids:set[str],raster_bounds,target_crs='EPSG:32635')->dict:
 """Validate polygon IDs, CRS, validity and extent coverage."""
 if areas.crs is None or not areas.crs.equals(rasterio.crs.CRS.from_user_input(target_crs)):
  raise ValueError(f'Area CRS must be {target_crs}')
 if 'area_id' not in areas or areas.area_id.isna().any() or areas.area_id.duplicated().any():
  raise ValueError('Unique area_id required')
 if set(areas.area_id)!=expected_ids:raise ValueError(f'Expected area IDs {sorted(expected_ids)}; got {sorted(areas.area_id)}')
 bounds_geom=geometry_box(*raster_bounds)
 results=[]
 for _,feature in areas.iterrows():
  geom=feature.geometry
  valid=geom is not None and not geom.is_empty and geom.is_valid and geom.geom_type in {'Polygon','MultiPolygon'}
  if not valid:raise ValueError(f'Invalid area geometry: {feature.area_id}')
  if not bounds_geom.covers(geom):raise ValueError(f'Area extends outside prediction extent: {feature.area_id}')
  results.append({'area_id':feature.area_id,'valid_geometry':valid,'fully_within_prediction_extent':bounds_geom.covers(geom),
   'intersects_prediction_extent':bounds_geom.intersects(geom)})
 return {'crs':areas.crs.to_string(),'features':len(areas),'ids':sorted(areas.area_id),
  'valid_geometries':len(results),'prediction_extent':list(raster_bounds),'area_coverage':results}


def main(argv=None)->int:
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--config',type=Path,default=ROOT/'config/paths_and_constants.yaml')
 p.add_argument('--delivery-dir',type=Path,required=True);p.add_argument('--areas',type=Path,required=True)
 p.add_argument('--horizontal-only',action='store_true',help='Skip vertical statistics, ablation and vertical figures')
 p.add_argument('--no-height-threshold',action='store_true',help='Disable the extra height signal gate; vegetation mask remains required in masked mode')
 p.add_argument('--baseline-horizontal',type=Path,help='Previous horizontal CSV for direct area-ID comparison')
 p.add_argument('--vegetation-mask',type=Path,help='Role 2 categorical mask; class 1 is vegetation only when declared by metadata')
 p.add_argument('--metadata',type=Path,help='Role 1 scene_metadata.csv for incidence/azimuth theory');p.add_argument('--area-csv',type=Path);p.add_argument('--image-dir',type=Path);p.add_argument('--cloud-mask',type=Path)
 p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--max-height-m',type=float,default=60)
 p.add_argument('--max-shift-m',type=float,default=30);p.add_argument('--canopy-threshold-m',type=float,default=2)
 p.add_argument('--min-correlation-pixels',type=int,default=1000);args=p.parse_args(argv)
 if args.no_height_threshold and not args.vegetation_mask:p.error('--no-height-threshold requires --vegetation-mask')
 logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
 if args.max_shift_m<=0 or args.max_height_m<=0 or args.min_correlation_pixels<3:raise ValueError('Search/height bounds must be positive and support >=3')
 if args.output_dir.exists():raise FileExistsError(f'Use new output directory: {args.output_dir}')
 args.output_dir.mkdir(parents=True)
 cfg=yaml.safe_load(args.config.read_text());imgdir=args.image_dir or ROOT/cfg['paths']['processed']
 rows={k:args.delivery_dir/v for k,v in FILES.items()}
 missing=[str(v) for v in rows.values() if not v.is_file()]
 if missing:raise FileNotFoundError(f'Missing RQ1 predictions: {missing}')
 audits=[prediction_audit(v,imgdir,args.max_height_m) for v in rows.values()]
 (args.output_dir/'prediction_validation.json').write_text(json.dumps(audits,indent=2))
 grid=assert_common_grid(list(rows.values()))
 if any(a['status']!='pass' for a in audits):raise ValueError(f'Prediction contract failed: {[a for a in audits if a["status"]!="pass"]}')
 maskpath=args.cloud_mask or imgdir/'kompsat_east_20220719_0p60m_cloudmask.tif'
 if args.vegetation_mask and not maskpath.is_file():raise FileNotFoundError(f'Vegetation-masked analysis requires the aligned cloud mask: {maskpath}')
 cloud={k:validate_cloud_mask(maskpath,rows[k]) for k in ('2022_picf','2022_raw8')} if maskpath.is_file() else {'path':str(maskpath),'present':False,'warning':'2022 cloud mask unavailable for independent cloud validation'}
 if maskpath.is_file() and not all(c['clouds_fully_nodata'] for c in cloud.values()):raise ValueError('Cloud-excluded prediction pixels are not all NoData')
 metadata=args.metadata or imgdir/'scene_metadata.csv'
 spec=importlib.util.spec_from_file_location('rq1_physics',Path(__file__).with_name('10_audit_offnadir_effects.py'))
 physics=importlib.util.module_from_spec(spec);spec.loader.exec_module(physics)
 with metadata.open(newline='') as f:scenes={r['scene_id']:r for r in csv.DictReader(f)}
 t1,t2=[physics.displacement(scenes[k],20) for k in ('kompsat_east_20210729','kompsat_east_20220719')]
 te=t2['east_m']-t1['east_m'];tn=t2['north_m']-t1['north_m']
 theory={'hypothetical_height_m':20,'2021':t1,'2022':t2,'radial_difference_m':t2['radial_m']-t1['radial_m'],'east_m':te,'north_m':tn,'magnitude_m':math.hypot(te,tn),'bearing_deg':math.degrees(math.atan2(te,tn))%360,'source':str(metadata.resolve())}
 areas=gpd.read_file(args.areas)
 required={f'E{i:02d}' for i in range(1,8)}
 with rasterio.open(rows['2021_picf']) as _base: area_validation=validate_area_layer(areas,required,_base.bounds)
 vegetation_validation=None
 if args.vegetation_mask:
  vegetation_validation=validate_vegetation_mask(args.vegetation_mask,rows['2021_picf'],areas)
 spreadsheet_ids=None
 if args.area_csv:
  with args.area_csv.open(encoding='utf-8-sig',newline='') as f: spreadsheet_ids={r['Area ID'].strip() for r in csv.DictReader(f) if r.get('Area ID','').strip() in required}
  if spreadsheet_ids!=required:raise ValueError(f'Spreadsheet/GeoJSON IDs differ: {spreadsheet_ids^required}')
 # Role 2 delivered approximate zones, not the coarse mask used to draw them.
 mask_files=list(args.areas.parent.glob('*mask*.tif'))+list(args.areas.parent.glob('*mask*.geojson'))
 mask_note=(f'Role 2 categorical mask {args.vegetation_mask.resolve()} is applied at class 1 only. It is 9.6 m screening support, not 0.6 m canopy detail; nearest-neighbour reprojection preserves classes. Class 2 cloud/shadow exclusion and class 255 NoData are not vegetation. The mask was derived from both East scenes and is not a temporally independent canopy reference. The predicted-height threshold remains an additional signal criterion.' if args.vegetation_mask else f'No vegetation mask supplied. Correlations use >= {args.canopy_threshold_m} m predicted-height texture as a proxy within E01-E05; candidate shifts require unambiguous peaks and visual vegetation review.')
 vertical=[];abl=[];horizontal=[];cover=[];vegetation_cover=[]
 datasets={k:rasterio.open(v) for k,v in rows.items()}
 mask_ds=rasterio.open(args.vegetation_mask) if args.vegetation_mask else None
 try:
  for _,area in areas.iterrows():
   aid=area.area_id;geom=area.geometry
   support_all=None
   for k,ds in datasets.items():
    arr,valid,_=_read_area(ds,geom); inside=geometry_mask([geom.__geo_interface__],out_shape=arr.shape,transform=ds.window_transform(area_window(ds,geom)),invert=True) if arr.size else np.zeros((0,0),bool)
    support_all=valid.copy() if support_all is None else support_all&valid
    cover.append({'area_id':aid,'condition':k,'area_pixel_count':int(inside.sum()),'valid_pixel_count':int(valid.sum()),'valid_fraction':float(valid.sum()/inside.sum()) if inside.sum() else 0})
   if not args.horizontal_only:
    for mode,s1,s2 in [('picf','2021_picf','2022_picf'),('raw8','2021_raw8','2022_raw8')]:
     r=area_vertical(aid,geom,datasets[s1],datasets[s2],extra_support=support_all);r['comparison']=mode;r['analysis_role']='main' if aid in {'E01','E02','E03','E04','E05'} else 'exploratory_mixed_cover';vertical.append(r)
    # All four conditions share the same valid support for the PICF ablation.
    q={r['comparison']:r for r in vertical if r['area_id']==aid}
    fields=['p95_difference_2022_minus_2021_m','maximum_difference_of_area_maxima_2022_minus_2021_m','mean_prediction_difference_2022_minus_2021_m','median_prediction_difference_2022_minus_2021_m','pixelwise_mae_m','pixelwise_rmse_m']
    ablrow={'area_id':aid,'2021_picf_raw8_identical_global':None}
    for f in fields:ablrow[f'picf_{f}']=q['picf'][f];ablrow[f'raw8_{f}']=q['raw8'][f];ablrow[f'picf_minus_raw8_{f}']=q['picf'][f]-q['raw8'][f] if q['picf'][f] is not None and q['raw8'][f] is not None else None
    abl.append(ablrow)
   # Load area windows for each calibrated raster and estimate predicted-canopy-like pattern shift.
   a,va,_=_read_area(datasets['2021_picf'],geom);b,vb,_=_read_area(datasets['2022_picf'],geom)
   w=area_window(datasets['2021_picf'],geom)
   inside=geometry_mask([geom.__geo_interface__],out_shape=a.shape,transform=datasets['2021_picf'].window_transform(w),invert=True) if a.size else np.zeros(a.shape,bool)
   vegetation_support=None
   if mask_ds is not None:
    mask_values=read_aligned_vegetation_mask(mask_ds,datasets['2021_picf'],w)
    vegetation_support=mask_values==1
    vals=mask_values[inside] if inside.any() else np.array([],dtype=np.uint8)
    class_counts={str(v):int(n) for v,n in zip(*[x.tolist() for x in np.unique(vals,return_counts=True)])}
    vegetation_cover.append({'area_id':aid,'analysis_role':'main E01-E05' if aid in {f'E{i:02d}' for i in range(1,6)} else 'exploratory mixed land-cover','mask_class_counts_in_area_window':class_counts,'vegetation_pixels_in_area':int((vegetation_support&inside).sum()),'area_pixels':int(inside.sum()),'source_mask_cell_area_m2':float(np.prod(vegetation_validation['resolution_m'])),'vegetation_fraction_of_area':float((vegetation_support&inside).sum()/inside.sum()) if inside.any() else 0,'common_valid_vegetation_pixels':int((vegetation_support&va&vb&inside).sum()),'common_valid_picf_pixels':int((va&vb&inside).sum()),'mask_resolution_m':vegetation_validation['resolution_m'][0]})
   try:
    corr=correlation(a,b,va&vb,va&vb,inside,datasets['2021_picf'].transform,max_shift_px=int(args.max_shift_m/datasets['2021_picf'].res[0]),threshold_m=None if args.no_height_threshold else args.canopy_threshold_m,min_pixels=args.min_correlation_pixels,vegetation_ref=vegetation_support,vegetation_target=vegetation_support)
   except ValueError as e:corr={'status':'unsuitable','reason':str(e)}
   surface=corr.pop('surface',None);corr.update(area_id=aid,analysis_role='main E01-E05' if aid in {f'E{i:02d}' for i in range(1,6)} else 'exploratory mixed land-cover',interpretation='vegetation-mask-constrained predicted-height texture; unsuitable peaks are not displacement measurements' if vegetation_support is not None else 'predicted-height texture within approximate tree zones; unsuitable peaks are not displacement measurements')
   if surface is not None:
    np.savez_compressed(args.output_dir/f'correlation_surface_{aid}.npz',correlation=np.array(surface),stride_px=corr['coarse_surface_pixel_stride'],pixel_size_m=datasets['2021_picf'].res[0])
    fig,ax=plt.subplots(figsize=(7,5));im=ax.imshow(surface,origin='upper',extent=[-(len(surface)//2+.5)*corr['coarse_surface_pixel_stride']*datasets['2021_picf'].res[0],(len(surface)//2+.5)*corr['coarse_surface_pixel_stride']*datasets['2021_picf'].res[0],-(len(surface)//2+.5)*corr['coarse_surface_pixel_stride']*datasets['2021_picf'].res[0],(len(surface)//2+.5)*corr['coarse_surface_pixel_stride']*datasets['2021_picf'].res[0]],cmap='viridis',vmin=-1,vmax=1);ax.plot(corr.get('proxy_peak_east_m',0),corr.get('proxy_peak_north_m',0),'r+',ms=12);fig.colorbar(im,ax=ax,label='Normalized correlation');ax.set(xlabel='Target shift East (m)',ylabel='Target shift North (m)',title=f'{aid} vegetation-masked correlation (provisional)' if args.vegetation_mask else f'{aid} unmasked correlation (exploratory)');fig.tight_layout();fig.savefig(args.output_dir/f'correlation_{aid}.png',dpi=180);plt.close(fig)
   horizontal.append(corr)
   if not args.horizontal_only and aid in {f'E{i:02d}' for i in range(1,8)} and a.size:
    common=va&vb&inside;d=np.where(common,b-a,np.nan)
    fig,ax=plt.subplots(figsize=(7,5));im=ax.imshow(d,cmap='coolwarm',vmin=-10,vmax=10);ax.set_title(f'{aid} PICF prediction difference · 2022 − 2021 (m)');fig.colorbar(im,ax=ax,label='Prediction difference (m)');fig.tight_layout();fig.savefig(args.output_dir/f'difference_{aid}_picf.png',dpi=180);plt.close(fig)
   if not args.horizontal_only and a.size and (va&vb).any():
    common=va&vb
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for vals,year in ((a[common],'2021-07-29'),(b[common],'2022-07-19')):
     axes[0].hist(vals,bins=np.linspace(0,args.max_height_m,121),density=True,histtype='step',label=year)
    axes[0].legend();axes[0].set(xlabel='Predicted height (m)',ylabel='Pixel density',title=f'{aid}: common valid n={int(common.sum())}')
    axes[1].hist((b-a)[common].astype(np.float64),bins=100);axes[1].set(xlabel='2022 minus 2021 prediction (m)',ylabel='Pixel count')
    fig.suptitle('CHMv2 · East KOMPSAT-3A · 0.60 m · PICF area-level comparison');fig.tight_layout();fig.savefig(args.output_dir/f'height_distributions_{aid}_picf.png',dpi=180);plt.close(fig)
    ar,vr,_=_read_area(datasets['2021_raw8'],geom);br,wr,_=_read_area(datasets['2022_raw8'],geom)
    fig,ax=plt.subplots(figsize=(7,5));im=ax.imshow(np.where(support_all,br-ar,np.nan),cmap='coolwarm',vmin=-10,vmax=10);ax.set_title(f'{aid} raw8 ablation: 2022 minus 2021 (m)');fig.colorbar(im,ax=ax,label='Prediction difference (m)');fig.tight_layout();fig.savefig(args.output_dir/f'difference_{aid}_raw8.png',dpi=180);plt.close(fig)
 finally:
  for d in datasets.values():d.close()
  if mask_ds is not None: mask_ds.close()
 # Whole-raster identity check 2021 PICF against raw8 in blocks.
 exact=True;unequal=0;mask_unequal=0;maxdiff=0.0;compared=0
 with rasterio.open(rows['2021_picf']) as a,rasterio.open(rows['2021_raw8']) as b:
  for _,w in a.block_windows(1):
   x=a.read(1,window=w);y=b.read(1,window=w);mask_unequal+=int(((x==-9999)!=(y==-9999)).sum());m=(x!=-9999)&(y!=-9999);compared+=int(m.sum());unequal+=int((x[m]!=y[m]).sum())
   if m.any():maxdiff=max(maxdiff,float(np.abs(x[m]-y[m]).max()))
 exact=unequal==0 and mask_unequal==0
 for r in abl:r['2021_picf_raw8_identical_global']=exact;r['2021_picf_raw8_unequal_valid_pixels_global']=unequal;r['2021_picf_raw8_unequal_mask_pixels_global']=mask_unequal;r['2021_picf_raw8_max_abs_difference_m_global']=maxdiff
 # serialization
 for filename,data in [('prediction_validation.json',audits),('tree_area_validation.json',{**area_validation,'spreadsheet_ids_match':spreadsheet_ids==required if spreadsheet_ids is not None else None,'mask_files_found':mask_files,'mask_status':mask_note,'areas':[{ 'area_id':r.area_id,'name':r.get('name'),'site_type':r.get('site_type'),'area_ha':r.get('area_ha'),'geometry_area_ha':r.geometry.area/10000,'valid_geometry':r.geometry.is_valid} for _,r in areas.iterrows()]}),('cloud_mask_validation.json',cloud),('rq1_provenance.json',{'grid':grid,'predictions':{k:str(v.resolve()) for k,v in rows.items()},'prediction_sha256':{k:sha256(v) for k,v in rows.items()},'cloudmask_application_independently_checked':maskpath.is_file(),'vegetation_mask_validation':vegetation_validation,'vegetation_coverage':vegetation_cover,'script_sha256':sha256(Path(__file__)),'area_file':str(args.areas.resolve()),'area_sha256':sha256(args.areas),'parameters':vars(args),'theoretical_20m':theory,'horizontal_method':mask_note,'year_difference_limit':'approximately one year; growth, removal, land-cover change, view geometry, shadows and cloud effects are confounded','statistic_unit':'area/pixel summaries; E01-E05 polygons are approximate tree-mask analysis zones, not individual crowns'})]:
  (args.output_dir/filename).write_text(json.dumps(data,indent=2,default=str))
 if not args.horizontal_only:
  pd_write(args.output_dir/'vertical_comparison_picf.csv',[r for r in vertical if r['comparison']=='picf'])
  pd_write(args.output_dir/'vertical_comparison_raw8.csv',[r for r in vertical if r['comparison']=='raw8'])
  pd_write(args.output_dir/'picf_ablation_by_area.csv',abl)
  pd_write(args.output_dir/'per_condition_coverage.csv',cover)
  pd_write(args.output_dir/'common_valid_coverage.csv',[{k:r[k] for k in ('area_id','analysis_role','comparison','area_pixel_count','common_valid_pixel_count','common_valid_fraction')} for r in vertical])
 pd_write(args.output_dir/'horizontal_displacement_exploratory.csv',horizontal)
 if vegetation_validation is not None:
  (args.output_dir/'vegetation_mask_validation.json').write_text(json.dumps(vegetation_validation,indent=2))
  pd_write(args.output_dir/'vegetation_mask_coverage.csv',vegetation_cover)
 if args.baseline_horizontal:
  import pandas as pd
  baseline=pd.read_csv(args.baseline_horizontal)
  if 'area_id' not in baseline or baseline.area_id.duplicated().any():raise ValueError('Baseline requires unique area_id')
  pd.DataFrame(horizontal).merge(baseline,on='area_id',how='outer',suffixes=('_masked','_previous'),validate='one_to_one').to_csv(args.output_dir/'horizontal_comparison_with_previous.csv',index=False)
 # Empirical versus theoretical vector plot keeps distinctly labelled statuses.
 fig,ax=plt.subplots(figsize=(7,6));ax.quiver([0],[0],[te],[tn],angles='xy',scale_units='xy',scale=1,color='black',label='Theoretical 20 m relief differential')
 for r in horizontal:
  if r.get('status')=='proxy_candidate':ax.quiver([0],[0],[r['proxy_peak_east_m']],[r['proxy_peak_north_m']],angles='xy',scale_units='xy',scale=1,label=f"{r['area_id']} quality-passing peak: review required")
 ax.set(xlim=(-35,35),ylim=(-35,35),xlabel='East displacement (m)',ylabel='North displacement (m)',title=f'Theoretical relief vector; {sum(r.get("status")=="proxy_candidate" for r in horizontal)} quality-passing candidates (review required)');ax.legend(fontsize=7);ax.grid();fig.tight_layout();fig.savefig(args.output_dir/'theoretical_vs_empirical_exploratory.png',dpi=200);plt.close(fig)
 methods=f"""# RQ1 methods and limitations\n\nPrimary vertical comparison: 2021 PICF versus 2022 PICF, exact common grid, no resampling. For each area, only pixels valid in both predictions enter paired pixelwise metrics. Difference sign is 2022 minus 2021. MAE/RMSE here are pixelwise prediction disagreement, not absolute error or accuracy. Height predictions are not ground truth. A horizontal canopy shift can produce apparent pixelwise vertical disagreement. E01-E05 are approximate analysis zones traced from a ~10 m mask, not crown polygons. E06 includes buildings; E07 includes the road and a changed overpass junction; they are reported separately.\n\nHorizontal diagnostic: per-area normalized cross-correlation of local high-pass predicted-height patterns, using the additional >= {args.canopy_threshold_m} m signal gate in either prediction unless --no-height-threshold is supplied, using common valid support at source and target locations and a +/-{args.max_shift_m} m search. {mask_note} Only peaks passing diagnostics could be reviewed as area-level canopy-pattern displacement; rejected peaks are not empirical measurements. Conservative operational quality thresholds are not statistical confidence intervals. Broad peaks can fail the margin criterion even with high PSR. No forced estimate is reported. The 30 m default radius conservatively covers the theoretical displacement of a hypothetical 60 m object, not a search forced toward the 20 m vector. Background is subtracted with an 11x11-pixel masked box mean; no vegetation classification is implied. All four predictions use identical common support for vertical ablation metrics. Candidate quality also requires peak >=0.20, PSR >=3, peak-minus-best-competing-coarse-correlation margin >=0.10, and no search-boundary hit. The competitor search covers the entire finite coarse correlation surface outside the coarse peak's 3x3 neighbourhood, matching the PSR exclusion; it is not restricted to the local native-grid refinement. Outputs record the competitor count, scope, correlation and exclusion halfwidth in prediction pixels. A missing competitor leaves the margin undefined and the candidate unsuitable with an explicit reason. This definition differs from historical runs that compared only local fine candidates; saved outputs must not be reinterpreted as using the new definition. No second image registration was applied. Correlation peak, sidelobe ratio and boundary/ambiguity are reported.\n\nPICF versus raw8 is an ablation of radiometric processing, not accuracy. 2021 PICF/raw8 equality is independently checked globally. Pixel counts are spatially autocorrelated and are not treated as independent replicates. The seven polygons are not seven independent trees. Theoretical incidence/azimuth relief displacement is separately labelled and is not a measured CHMv2 shift. The scenes differ by about one year, and growth/removal, land-cover changes, shadows, sensor/view geometry and 2022 cloud masking remain limitations.\n"""
 summary={'category':'real prediction-based area comparison; theoretical vector separately identified',
  'vegetation_mask_applied':args.vegetation_mask is not None,'vegetation_mask_validation':vegetation_validation,'vegetation_coverage':vegetation_cover,'horizontal_only':args.horizontal_only,
  'prediction_contract_pass':all(a['status']=='pass' for a in audits),
  '2021_picf_raw8_identical':exact,'main_area_ids':['E01','E02','E03','E04','E05'],
  'exploratory_mixed_area_ids':['E06','E07'],'sign_convention':'2022 minus 2021',
  'vertical_support':'intersection of all four prediction masks within each area; identical support for ablation',
  'vertical_picf': [r for r in vertical if r['comparison']=='picf'],
  'picf_ablation':abl,'horizontal_diagnostics':horizontal,
  'horizontal_status':'provisional candidates requiring vegetation review' if any(r['status']=='proxy_candidate' for r in horizontal) else 'unresolved: no area passes this method quality gate',
  'measured_individual_crown_displacement':'unavailable: polygons are analysis areas, not paired individual crowns',
  'theoretical_20m':theory,'interpretation':'prediction disagreement, not height accuracy, growth measurement or isolated causal off-nadir effect'}
 (args.output_dir/'rq1_summary.json').write_text(json.dumps(summary,indent=2))
 methods += f"\nRun-specific horizontal method: {mask_note}\nHeight gate disabled: {args.no_height_threshold}. When a vegetation mask is supplied, background means use only finite, common-valid class-1 pixels in each acquisition, inside the area. At each shift both reference and target positions must pass the same class-1 mask. Support may shrink with shift; reported counts are pixels, not independent trees or observations. The joint-date NDVI and historical model screening may exclude changed vegetation and constrain displacement near mask edges. E06/E07 remain exploratory. No independent physical canopy movement or growth is established. Passing candidates still require visual review.\n"
 if args.horizontal_only:methods += "\nHorizontal-only run: no vertical statistics/ablation were calculated or written. Existing vertical outputs are preserved.\n"
 (args.output_dir/'methods_and_limitations.md').write_text(methods)
 LOG.info('RQ1 analysis outputs: %s',args.output_dir);return 0


def pd_write(path,rows):
 import pandas as pd
 pd.DataFrame(rows).to_csv(path,index=False)

if __name__=='__main__':raise SystemExit(main())
