"""Expand RQ3 with explicitly defined centerline sampling strips, not road widths.

Cached OSM XML only; no network. Prediction-independent spatial sampling and two
explicit sampling-width settings make these exploratory supports reproducible.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import logging
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from collections import Counter

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds, Window
from shapely.geometry import LineString, box
from shapely.ops import substring, unary_union
import yaml

from prepare_rq3_vegetation import classify_features
from rq3_pixel_metrics import summarize_zones

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger('rq3_roads')
ALLOWED = {'primary', 'secondary', 'tertiary', 'residential', 'living_street', 'unclassified', 'primary_link', 'secondary_link', 'tertiary_link'}


def parse_width(value: str | None) -> float | None:
    """Accept unambiguous positive metric widths; reject estimates/ranges/units."""
    if value is None:
        return None
    try:
        width = float(value.removesuffix(' m').strip())
    except ValueError:
        return None
    return width if math.isfinite(width) and width > 0 else None


def read_roads(paths: list[Path], crs: str) -> tuple[gpd.GeoDataFrame, dict]:
    """Merge cached OSM nodes/ways and retain existing motor-road classes."""
    nodes, ways = {}, {}
    for path in paths:
        for item in ET.parse(path).getroot():
            if item.tag == 'node':
                nodes[item.attrib['id']] = (float(item.attrib['lon']), float(item.attrib['lat']))
            elif item.tag == 'way':
                ways[item.attrib['id']] = item
    rows, excluded, counts = [], Counter(), Counter()
    for osm_id, item in ways.items():
        tags = {tag.attrib['k']: tag.attrib['v'] for tag in item.findall('tag')}
        if 'highway' not in tags:
            continue
        counts[tags['highway']] += 1
        if tags['highway'] not in ALLOWED:
            excluded['not_included_motor_road_class'] += 1
            continue
        if any(tags.get(key, 'no') not in {'no', '0', 'false'} for key in ['bridge', 'tunnel', 'covered']) or tags.get('area') == 'yes':
            excluded['bridge_tunnel_covered_or_area'] += 1
            continue
        if tags.get('surface') in {'unpaved', 'dirt', 'ground', 'earth', 'grass', 'gravel', 'sand', 'mud'}:
            excluded['explicitly_unpaved'] += 1
            continue
        refs = [node.attrib['ref'] for node in item.findall('nd')]
        if len(refs) < 2 or any(ref not in nodes for ref in refs):
            excluded['incomplete_coordinates'] += 1
            continue
        geom = LineString([nodes[ref] for ref in refs])
        if not geom.is_valid or geom.length == 0:
            excluded['degenerate_geometry'] += 1
            continue
        rows.append({'source_id': f'osm:way:{osm_id}', 'osm_id': int(osm_id), 'source':'osm', 'type':'road',
                     'highway':tags['highway'], 'name':tags.get('name'), 'surface':tags.get('surface','unspecified'),
                     'width_tag':tags.get('width'), 'width_m':parse_width(tags.get('width')),
                     'osm_tags':json.dumps(tags,sort_keys=True), 'timestamp':item.attrib.get('timestamp'), 'geometry':geom})
    if not rows:
        raise ValueError('No complete eligible motor-road ways in cached OSM inputs')
    frame = gpd.GeoDataFrame(rows,geometry='geometry',crs=4326).to_crs(crs)
    return frame, {'all_highway_class_counts':dict(counts),'exclusions':dict(excluded),'retained_source_ways_before_aoi':len(frame)}


def segment_roads(roads: gpd.GeoDataFrame, extent, *, length_m: float, sampling_widths: list[float], buildings) -> gpd.GeoDataFrame:
    """Segment whole OSM lines and reject strips intersecting mapped buildings."""
    if not math.isfinite(length_m) or length_m <= 0 or not sampling_widths or any(not math.isfinite(w) or w <= 0 for w in sampling_widths):
        raise ValueError('Segment length and full sampling widths must be positive')
    rows = []
    widest = max(sampling_widths)
    for _, road in roads.iterrows():
        line = road.geometry
        if not line.intersects(extent):
            continue
        for start in np.arange(0,line.length,length_m):
            stop = min(start+length_m,line.length)
            if stop-start < length_m/2:
                continue
            part = substring(line,float(start),float(stop))
            strip = part.buffer(widest/2,cap_style=2)
            if not extent.covers(strip) or (buildings is not None and strip.intersects(buildings)):
                continue
            rec = road.drop(labels='geometry').to_dict()
            rec.update(source_id=f'{road.source_id}:segment:{start:g}', start_m=float(start), end_m=float(stop), geometry=part)
            rows.append(rec)
    return gpd.GeoDataFrame(rows,geometry='geometry',crs=roads.crs)


def spatial_sample(segments: gpd.GeoDataFrame, count: int, *, cell_m: float, seed: int) -> gpd.GeoDataFrame:
    """Round-robin spatial grid cells with seeded hashes; no predictions used."""
    if count <= 0 or not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError('Sample count and spatial cell size must be positive')
    s = segments.copy()
    mid = s.geometry.interpolate(.5,normalized=True)
    s['_cell']=[f'{math.floor(x/cell_m)}:{math.floor(y/cell_m)}' for x,y in zip(mid.x,mid.y)]
    s['_hash']=[hashlib.sha256(f'{seed}:{v}'.encode()).hexdigest() for v in s.source_id]
    s=s.sort_values(['_cell','_hash']);s['_rank']=s.groupby('_cell').cumcount()
    return s.sort_values(['_rank','_hash']).head(count).drop(columns=['_cell','_hash','_rank']).reset_index(drop=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def per_feature_scores(frame: gpd.GeoDataFrame, predictions: dict[str,Path], cloud_path:Path) -> list[dict]:
    """Retain paired common-support per-segment exceedances for visual sampling."""
    from contextlib import ExitStack
    rows=[]
    with ExitStack() as stack:
        ds={k:stack.enter_context(rasterio.open(p)) for k,p in predictions.items()};first=next(iter(ds.values()));cloud=stack.enter_context(rasterio.open(cloud_path))
        for _,feat in frame.iterrows():
            if feat.zone=='unknown':continue
            raw=from_bounds(*feat.geometry.bounds,first.transform);c0=max(0,math.floor(raw.col_off));r0=max(0,math.floor(raw.row_off));c1=min(first.width,math.ceil(raw.col_off+raw.width));r1=min(first.height,math.ceil(raw.row_off+raw.height))
            if c1<=c0 or r1<=r0:continue
            win=Window(c0,r0,c1-c0,r1-r0);valid=geometry_mask([feat.geometry.__geo_interface__],(r1-r0,c1-c0),first.window_transform(win),invert=True)
            blocks={k:d.read(1,window=win) for k,d in ds.items()}
            for k,d in ds.items():valid &= (blocks[k]!=d.nodata)&np.isfinite(blocks[k])&(d.read_masks(1,window=win)>0)
            valid &= cloud.read(1,window=win)==0
            for k,b in blocks.items():
                v=b[valid];rows.append({'source_id':feat.source_id,'zone':feat.zone,'ndvi_threshold':feat.ndvi_threshold,'prediction_id':k,'valid_pixels':len(v),'above_1m':int((v>1).sum()),'above_2m':int((v>2).sum()),'max_m':float(v.max()) if len(v) else None,'mean_m':float(v.mean()) if len(v) else None})
    return rows


def render_road_review(report: Path, controls_path: Path, crop: Path, image_paths: list[Path], prediction_paths: list[Path], cloud_path: Path) -> None:
    """Create a reproducible mixed outcome-stratified 16-case visual sample.

    Order predictions as 2021PICF,2022PICF,2021RAW8,2022RAW8. All central far
    cases plus seeded near positive/zero samples; never infer a causal fraction
    from this selected review set. Optical panels omit selection/predictions.
    """
    from contextlib import ExitStack
    import pandas as pd
    from prepare_rq3_visual_review import render_case, render_montages
    crop.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(report/'per_segment_statistics.csv')
    f = f[(f.ndvi_threshold == .2) & (f.sampling_full_width_m == 1.2)]
    g = f.groupby(['source_id', 'zone']).agg(any_above2=('above_2m', 'max'), any_above1=('above_1m', 'max')).reset_index()
    positive = g[(g.zone == 'zone2') & (g.any_above2 > 0)]
    zero = g[(g.zone == 'zone2') & (g.any_above1 == 0)]
    sets = [('far_all', g[g.zone == 'zone1']),
            ('near_positive_srs', positive.sample(min(6, len(positive)), random_state=20261211)),
            ('near_zero_srs', zero.sample(min(6, len(zero)), random_state=20261211))]
    rows = [{**r, 'selection': label} for label, sample in sets for r in sample.to_dict('records')]
    cases = pd.DataFrame(rows).sample(frac=1, random_state=17).reset_index(drop=True)
    cases['case_id'] = [f'R{i+1:02d}' for i in range(len(cases))]
    controls = gpd.read_file(controls_path).set_index('source_id')
    manifest = []
    with ExitStack() as stack:
        images = [stack.enter_context(rasterio.open(p)) for p in image_paths]
        predictions = [stack.enter_context(rasterio.open(p)) for p in prediction_paths]
        cloud = stack.enter_context(rasterio.open(cloud_path))
        for case in cases.itertuples():
            meta = render_case(case, controls.loc[case.source_id].geometry, images, predictions, cloud, crop, min_pixels=200)
            manifest.append({**case._asdict(), **meta})
        render_montages(cases.case_id.tolist(), crop)
    cases.to_csv(report/'visual_review_cases.csv', index=False)
    (report/'visual_review_manifest.json').write_text(json.dumps({'cases': manifest,
        'selection': 'All central far; seeded six near >2 and six near no >1. Mixed outcome-stratified sample; no causal population proportion.',
        'crop_path': str(crop)}, indent=2))


def main(argv=None)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review-crop-dir',type=Path,help='optional native optical review chips, ignored processed location');p.add_argument('--config',type=Path,default=ROOT/'config/paths_and_constants.yaml');p.add_argument('--cached-osm-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--report-dir',type=Path,required=True)
    p.add_argument('--images',type=Path,nargs=2,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--cloud-mask',type=Path,required=True);p.add_argument('--predictions',type=Path,nargs='+',required=True)
    p.add_argument('--sampling-widths',type=float,nargs='+',required=True);p.add_argument('--segment-length-m',type=float,required=True);p.add_argument('--spatial-cell-m',type=float,required=True);p.add_argument('--sample-count',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--ndvi-thresholds',type=float,nargs='+',required=True);p.add_argument('--overwrite',action='store_true')
    a=p.parse_args(argv);logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s');resolve=lambda q:q if q.is_absolute() else ROOT/q
    cfg=yaml.safe_load(resolve(a.config).read_text());out=resolve(a.output_dir);report=resolve(a.report_dir)
    if not a.overwrite and ((out.exists() and any(out.iterdir())) or (report.exists() and any(report.iterdir()))):raise FileExistsError('Choose empty derived output/report directories')
    out.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    paths=sorted(resolve(a.cached_osm_dir).glob('map_tile*.osm'))
    if not paths:raise FileNotFoundError('No cached map_tile*.osm inputs')
    roads,inventory=read_roads(paths,cfg['crs']);extent=unary_union(gpd.read_file(ROOT/cfg['aoi']['east_overlap']).geometry)
    buildings=gpd.read_file(resolve(a.cached_osm_dir)/'osm_buildings_east.geojson');built=unary_union(buildings.geometry)
    segments=segment_roads(roads,extent,length_m=a.segment_length_m,sampling_widths=a.sampling_widths,buildings=built);sample=spatial_sample(segments,a.sample_count,cell_m=a.spatial_cell_m,seed=a.seed)
    sample.to_file(out/'sampled_centerlines.geojson',driver='GeoJSON');roads[roads.intersects(extent)].to_file(out/'source_centerlines.geojson',driver='GeoJSON')
    inventory.update(candidate_segment_count=len(segments),sample_count=len(sample),width_tag_motor_road_count=int(roads[roads.intersects(extent)].width_m.notna().sum()))
    protocol={'definition':'Exploratory narrow centerline sampling strips, NOT inferred or measured road widths','sampling_widths_m':a.sampling_widths,'segment_length_m':a.segment_length_m,'sample_count':a.sample_count,'seed':a.seed,'spatial_cell_m':a.spatial_cell_m,'no_model_selection':True,'inventory':inventory,'raw_sources':[{'path':str(q),'sha256':hashlib.sha256(q.read_bytes()).hexdigest()} for q in paths],'exclusions':'Foot/path/track/service/motorway/construction/proposed, bridges/tunnels/covered, explicitly unpaved and widest strip touching any current OSM building are excluded. Surface-unspecified retained pending optical review.'}
    (out/'sampling_protocol.json').write_text(json.dumps(protocol,indent=2));(report/'sampling_protocol.json').write_text(json.dumps(protocol,indent=2))
    predictions={q.stem:resolve(q) for q in a.predictions};allstats=[];allfeatures=[]
    for width in a.sampling_widths:
        support=sample.copy();support.geometry=support.geometry.buffer(width/2,cap_style=2);support['sampling_full_width_m']=width
        folder=out/f'width_{width:g}'.replace('.','p');folder.mkdir(exist_ok=True);support.to_file(folder/'sampling_strips.geojson',driver='GeoJSON')
        frames,manifest=classify_features(support,[resolve(q) for q in a.images],resolve(a.cloud_mask),json.loads(resolve(a.metadata).read_text()),a.ndvi_thresholds,float(cfg['controls']['vegetation_buffer_m']),cfg['crs'])
        manifest.update(sampling_protocol=protocol,zone_counts={str(t):f.zone.value_counts().to_dict() for t,f in frames.items()})
        for t,f in frames.items():
            sub=folder/f'threshold_{t:g}'.replace('.','p');sub.mkdir(exist_ok=True);f.to_file(sub/'all_controls.geojson',driver='GeoJSON')
            zones={z:list(f.loc[f.zone==z].geometry) for z in ['zone1','zone2']}
            stats=summarize_zones(zones,predictions,thresholds=cfg['controls']['fpr_thresholds_m'],expected_crs=cfg['crs'],cloud_mask_path=resolve(a.cloud_mask),temporary_dir=report)
            for row in stats:row.update(ndvi_threshold=t,sampling_full_width_m=width,eligible_segments=int((f.zone==row['zone']).sum()))
            allstats.extend(stats)
            feature=per_feature_scores(f,predictions,resolve(a.cloud_mask))
            for r in feature:r['sampling_full_width_m']=width
            allfeatures.extend(feature)
        (folder/'vegetation_protocol.json').write_text(json.dumps(manifest,indent=2))
    write_csv(report/'pooled_centerline_statistics.csv',allstats);write_csv(report/'per_segment_statistics.csv',allfeatures)
    (report/'SUMMARY.md').write_text('# Expanded road centerline sampling\n\n'+json.dumps(inventory,indent=2)+'\n\nThe 1.2/2.4 m full widths define sampling supports, not measured roadway widths. Optical visual review is required for road existence, paving, crown overlap and source-date mismatch. Joint prediction support uses unique pixels; full segment geometry defines distance stratum. No model-based selection. Current OSM dates differ from imagery.\n')
    if a.review_crop_dir:
        render_road_review(report,out/'width_1p2/threshold_0p2/all_controls.geojson',resolve(a.review_crop_dir),[resolve(q) for q in a.images],[resolve(q) for q in a.predictions],resolve(a.cloud_mask))
    LOG.info('Finished %d centerline samples; %s',len(sample),report);return 0


if __name__=='__main__':raise SystemExit(main())
