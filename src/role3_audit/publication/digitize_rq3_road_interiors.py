"""Freeze purposive road-interior patches from blind optical review, then score.

Vertices were manually chosen in shared UTM coordinates while inspecting only
2021/2022 RGB panels, before inspecting model overlays at these new patches.
Patch dimensions define sample support, not roadway widths. External reviewers
must accept/reject visibility before scientific interpretation.
"""
from __future__ import annotations
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import argparse, hashlib, json, logging
import geopandas as gpd
from shapely.geometry import box
import rasterio,yaml
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_rq3_vegetation import classify_features
from rq3_pixel_metrics import summarize_zones
from expand_rq3_road_controls import write_csv,per_feature_scores
from prepare_rq3_visual_review import render_case,render_montages
ROOT=Path(__file__).resolve().parents[3]
# Native projected display coordinates selected from blind R01-R16 optical
# packets, using shared grid axes. Small interiors deliberately avoid visible
# cars, shadows, canopy and apparent road edges where both dates are readable.
def load_patches(path: Path):
 """Read reviewed patch specifications from a local, unpublished JSON input."""
 records=json.loads(path.read_text())
 if not records:
  raise ValueError('No reviewed road patches supplied')
 patches=[]
 for case,bounds,note in records:
  if len(bounds)!=4 or not all(__import__('math').isfinite(v) for v in bounds):
   raise ValueError('Patch bounds must contain four finite coordinates')
  west,south,east,north=bounds
  if west>=east or south>=north:
   raise ValueError('Patch bounds must have positive area')
  patches.append((case,tuple(bounds),note))
 if len({r[0] for r in patches})!=len(patches):
  raise ValueError('Patch identifiers must be unique')
 return patches


def validate_patch_bounds(frame: gpd.GeoDataFrame, image_bounds) -> None:
 """Fail before scoring if a frozen patch falls outside the optical extent."""
 coverage=box(*image_bounds)
 outside=frame.loc[~frame.geometry.map(coverage.covers)]
 if not outside.empty:
  cases=', '.join(outside.case_id.tolist())
  raise ValueError(f'Manually digitized patches fall outside the optical image extent: {cases}')


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--patches-json',type=Path,required=True,help='Local reviewed [case_id, bounds, note] records; never publish this input');p.add_argument('--config',type=Path,default=ROOT/'config/paths_and_constants.yaml');p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--report-dir',type=Path,required=True);p.add_argument('--crop-dir',type=Path,required=True);p.add_argument('--images',type=Path,nargs=2,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--cloud-mask',type=Path,required=True);p.add_argument('--predictions',type=Path,nargs=4,required=True);p.add_argument('--ndvi-thresholds',type=float,nargs='+',required=True);p.add_argument('--overwrite',action='store_true');a=p.parse_args(argv)
 resolve=lambda q:q if q.is_absolute() else ROOT/q;out,report,crop=[resolve(q) for q in [a.output_dir,a.report_dir,a.crop_dir]]
 if not a.overwrite and any(q.exists() and any(q.iterdir()) for q in [out,report,crop]):raise FileExistsError('Choose fresh output directories')
 for q in [out,report,crop]:q.mkdir(parents=True,exist_ok=True)
 patches=load_patches(resolve(a.patches_json))
 cfg=yaml.safe_load(resolve(a.config).read_text());rows=[{'source_id':'manual:'+cid,'case_id':'M'+cid[1:],'parent_case_id':cid,'source':'blind_two_date_optical_digitization','type':'road','geometry':box(*bounds),'notes_both_dates':note} for cid,bounds,note in patches]
 frame=gpd.GeoDataFrame(rows,geometry='geometry',crs=cfg['crs'])
 images=[resolve(q) for q in a.images]
 with rasterio.open(images[0]) as ref:
  validate_patch_bounds(frame,ref.bounds)
  grid=(ref.crs,ref.transform,ref.width,ref.height)
  for image_path in images[1:]:
   with rasterio.open(image_path) as ds:
    if (ds.crs,ds.transform,ds.width,ds.height)!=grid:
     raise ValueError(f'Optical images do not share a grid: {image_path}')
 path=out/'frozen_optical_road_interiors.geojson';frame.to_file(path,driver='GeoJSON')
 digest=hashlib.sha256(path.read_bytes()).hexdigest()
 protocol={'frozen_geometry':str(path),'sha256':digest,'sample_count':len(frame),'selection':'Purposive small visible exposed paved-road interiors in 12 of original16 blind optical contexts; new geometry frozen before prediction access. No width imputation. Avoiding occlusions is intentionally conservative.','review_status':'pending independent acceptance','vertices':[{'parent_case_id':cid,'bounds':bounds,'notes_both_dates':note} for cid,bounds,note in patches],'limitation':'Original contexts were selected partly by mapped-support prediction exceedance. New patches use optical evidence only, but this context ascertainment prevents population inference.'}
 (out/'digitization_protocol.json').write_text(json.dumps(protocol,indent=2));(report/'digitization_protocol.json').write_text(json.dumps(protocol,indent=2))
 # The immutable geometry and its checksum exist before any prediction is opened.
 predictions={q.stem:resolve(q) for q in a.predictions};cloud=resolve(a.cloud_mask)
 frames,manifest=classify_features(frame,images,cloud,json.loads(resolve(a.metadata).read_text()),a.ndvi_thresholds,float(cfg['controls']['vegetation_buffer_m']),cfg['crs']);allrows=[];features=[]
 for t,f in frames.items():
  sub=out/f'threshold_{t:g}'.replace('.','p');sub.mkdir(exist_ok=True);f.to_file(sub/'all_controls.geojson',driver='GeoJSON')
  stats=summarize_zones({z:list(f.loc[f.zone==z].geometry) for z in ['zone1','zone2']},predictions,thresholds=cfg['controls']['fpr_thresholds_m'],expected_crs=cfg['crs'],cloud_mask_path=cloud,temporary_dir=report)
  for r in stats:r.update(ndvi_threshold=t,eligible_patches=int((f.zone==r['zone']).sum()))
  allrows.extend(stats);features.extend(per_feature_scores(f,predictions,cloud))
 manifest['zone_counts']={str(t):f.zone.value_counts().to_dict() for t,f in frames.items()};manifest['frozen_geometry_sha256']=digest
 (out/'vegetation_protocol.json').write_text(json.dumps(manifest,indent=2));write_csv(report/'pooled_optical_road_statistics.csv',allrows);write_csv(report/'per_patch_statistics.csv',features)
 with ExitStack() as stack:
  im=[stack.enter_context(rasterio.open(q)) for q in images];pred=[stack.enter_context(rasterio.open(q)) for q in predictions.values()];cl=stack.enter_context(rasterio.open(cloud));meta=[]
  for r in frame.itertuples():
   rendered=render_case(r,r.geometry,im,pred,cl,crop,min_pixels=200,geometry_label='manually digitized visible road-interior patch')
   meta.append({'case_id':r.case_id,'source_id':r.source_id,'parent_case_id':r.parent_case_id,**rendered})
  render_montages(frame.case_id.tolist(),crop)
 (report/'visual_review_manifest.json').write_text(json.dumps(meta,indent=2))
 print(json.dumps(manifest['zone_counts']));return 0
if __name__=='__main__':raise SystemExit(main())
