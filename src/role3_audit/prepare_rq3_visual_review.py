"""Prepare reproducible RQ3 visual-review samples, never automatic causal labels.

Blind optical panels omit predictions and selection stratum. Model overlays are
separate second-pass panels. Licensed crop images remain under ignored data/.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Sequence
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

ROOT=Path(__file__).resolve().parents[2]
LOG=logging.getLogger('rq3_visual_review')


def feature_measurement(geometry, predictions, cloud):
    """Count raw strict exceedances on common support inside one polygon."""
    ref=predictions[0]
    w=from_bounds(*geometry.bounds,ref.transform)
    c0=max(0,math.floor(w.col_off));r0=max(0,math.floor(w.row_off))
    c1=min(ref.width,math.ceil(w.col_off+w.width));r1=min(ref.height,math.ceil(w.row_off+w.height))
    if c1<=c0 or r1<=r0:return {'valid_pixels':0,'any_count_above_1m':0,'any_count_above_2m':0}
    window=Window(c0,r0,c1-c0,r1-r0)
    inside=geometry_mask([geometry.__geo_interface__],(r1-r0,c1-c0),ref.window_transform(window),invert=True)
    common=inside & (cloud.read(1,window=window)==0) & (cloud.read_masks(1,window=window)>0)
    blocks=[]
    for ds in predictions:
        a=ds.read(1,window=window)
        common &= np.isfinite(a)&(a!=ds.nodata)&(ds.read_masks(1,window=window)>0)
        blocks.append(a)
    result={'valid_pixels':int(common.sum())}
    for t in (1,2):
        union=np.zeros(common.shape,bool)
        for i,a in enumerate(blocks):
            exceeded=common&(a>t);union|=exceeded
            result[f'prediction_{i}_count_above_{t}m']=int(exceeded.sum())
        result[f'any_count_above_{t}m']=int(union.sum())
    return result


def select_cases(census:pd.DataFrame, near_positive_n:int, zero_n:int,seed:int)->pd.DataFrame:
    """Census far positives; sample near positives/zeros by simple random sampling.

    Selection uses any-prediction exceedance, and near membership refers to the
    central optical threshold. Inclusion probabilities apply to feature sampling,
    not pixels. The mixture is not a representative citywide error sample.
    """
    rng=np.random.default_rng(seed)
    far=(census.zone_0p2.eq('zone1')|census.zone_0p3.eq('zone1'))&(census.any_count_above_1m>0)
    groups=[('far_positive_census',census[far],None),
            ('near_above_2m_srs',census[~far&census.zone_0p2.eq('zone2')&(census.any_count_above_2m>0)],near_positive_n),
            ('near_no_above_1m_srs',census[~far&census.zone_0p2.eq('zone2')&(census.valid_pixels>0)&(census.any_count_above_1m==0)],zero_n)]
    selected=[]
    for name,frame,n in groups:
        frame=frame.sort_values('source_id');population=len(frame)
        size=population if n is None else min(n,population)
        positions=np.sort(rng.choice(population,size=size,replace=False)) if size else []
        sample=frame.iloc[positions].copy()
        sample['selection_stratum']=name;sample['population_features']=population
        sample['selected_features']=size;sample['inclusion_probability']=size/population if population else None
        selected.append(sample)
    out=pd.concat(selected,ignore_index=True)
    # Shuffle case ordering to keep blind reviewers unaware of sample stratum.
    out=out.iloc[rng.permutation(len(out))].reset_index(drop=True)
    out['case_id']=[f'B{i+1:03d}' for i in range(len(out))]
    return out


def joint_stretch(arrays:list[np.ndarray])->tuple[list[np.ndarray],list[list[float]]]:
    """Shared per-channel 2–98% DN stretch across both dates; display only."""
    bounds=[]
    for band in range(3):
        vals=np.concatenate([a[band][a[band]>0] for a in arrays])
        lo,hi=np.percentile(vals,[2,98]) if vals.size else (0,1)
        bounds.append([float(lo),float(max(hi,lo+1))])
    return [np.moveaxis(np.stack([np.clip((a[i]-lo)/(hi-lo),0,1) for i,(lo,hi) in enumerate(bounds)]),0,-1) for a in arrays],bounds


def main_review_subset(cases:pd.DataFrame)->pd.DataFrame:
    """Bound review to high-exceedance census, central far census, and small SRS.

    Existing case IDs are immutable. Seeded subsampling of the original simple
    random samples preserves SRS inclusion probability n/population.
    """
    far=cases[cases.selection_stratum.eq('far_positive_census') &
              ((cases.any_count_above_2m>0)|cases.zone_0p2.eq('zone1'))]
    near=cases[cases.selection_stratum.eq('near_above_2m_srs')]
    zero=cases[cases.selection_stratum.eq('near_no_above_1m_srs')]
    near=near.sample(n=min(4,len(near)),random_state=1731).copy()
    zero=zero.sample(n=min(3,len(zero)),random_state=1731).copy()
    for sample in [near,zero]:
        if len(sample):sample['inclusion_probability']=len(sample)/sample.population_features
    return pd.concat([far,near,zero]).sort_values('case_id')


def render_montages(case_ids:list[str],crops:Path)->None:
    """Create four-row case pages from existing panels without modifying IDs."""
    for mode in ['blind','overlay']:
        for start in range(0,len(case_ids),4):
            fig,axes=plt.subplots(4,1,figsize=(12,12))
            for ax in axes:ax.axis('off')
            for i,case in enumerate(case_ids[start:start+4]):
                axes[i].imshow(plt.imread(crops/f'{case}_{mode}.png'))
            fig.subplots_adjust(left=0,right=1,bottom=0,top=1,hspace=0)
            fig.savefig(crops/f'main_{mode}_page{start//4+1:02d}.png',dpi=150)
            plt.close(fig)


def draw_geometry(ax,geometry,color='cyan'):
    for geom in getattr(geometry,'geoms',[geometry]):
        x,y=geom.exterior.xy;ax.plot(x,y,color=color,linewidth=1)
        for ring in geom.interiors:
            x,y=ring.xy;ax.plot(x,y,color=color,linewidth=.7)


def render_case(case,geometry,images,predictions,cloud,output:Path,min_pixels:int=400,
                geometry_label:str='current OSM footprint',overlay_threshold:float=2,
                output_suffix:str='')->dict:
    """Render identical native-grid context, optical first then predictions."""
    ref=images[0];x0,y0,x1,y1=geometry.bounds
    half=max(min_pixels*ref.res[0]/2,(x1-x0)/2+25,(y1-y0)/2+25)
    cx,cy=geometry.centroid.x,geometry.centroid.y
    raw=from_bounds(cx-half,cy-half,cx+half,cy+half,ref.transform)
    c0=max(0,math.floor(raw.col_off));r0=max(0,math.floor(raw.row_off))
    c1=min(ref.width,math.ceil(raw.col_off+raw.width));r1=min(ref.height,math.ceil(raw.row_off+raw.height))
    window=Window(c0,r0,c1-c0,r1-r0)
    bounds=rasterio.windows.bounds(window,ref.transform);extent=[bounds[0],bounds[2],bounds[1],bounds[3]]
    arrays=[ds.read([1,2,3],window=window).astype('float32') for ds in images]
    rgbs,stretch=joint_stretch(arrays)
    # Local detail is an additional native-grid display; it does not alter crop pixels.
    detail=geometry.buffer(20).bounds
    paths={}
    for mode in ['blind','overlay']:
        columns=2 if mode=='blind' else 4
        fig,axes=plt.subplots(1,columns,figsize=(5.5*columns,5.5),squeeze=False)
        for i,ax in enumerate(axes[0]):
            date_idx=i if mode=='blind' else (0 if i<2 else 1)
            ax.imshow(rgbs[date_idx],extent=extent,interpolation='nearest')
            draw_geometry(ax,geometry)
            if mode=='overlay':
                # Prediction order 2021 PICF,2022 PICF,2021 RAW8,2022 RAW8.
                pidx=[0,2,1,3][i];ds=predictions[pidx];a=ds.read(1,window=window)
                valid=np.isfinite(a)&(a!=ds.nodata)&(ds.read_masks(1,window=window)>0)&(cloud.read(1,window=window)==0)
                masked=np.ma.masked_where(~valid|(a<=overlay_threshold),a)
                ax.imshow(masked,extent=extent,cmap='magma',vmin=overlay_threshold,vmax=15,alpha=.65,interpolation='nearest')
                ax.set_title(('2021' if date_idx==0 else '2022')+' '+('PICF' if i%2==0 else 'RAW8')+f'; height >{overlay_threshold:g} m overlay')
            else:ax.set_title('2021-07-29' if date_idx==0 else '2022-07-19')
            ax.set_xlim(detail[0],detail[2]);ax.set_ylim(detail[1],detail[3]);ax.set_aspect('equal')
            ax.ticklabel_format(style='plain',useOffset=False);ax.tick_params(labelsize=7)
        fig.suptitle(f'{case.case_id}: {geometry_label} (cyan); native 0.60 m optical context')
        fig.tight_layout();path=output/f'{case.case_id}_{mode}{output_suffix}.png';fig.savefig(path,dpi=140);plt.close(fig);paths[mode]=str(path.resolve())
    # Four-band source windows retain full 400+px context; no downsampling.
    for i,ds in enumerate(images):
        profile=ds.profile.copy();profile.update(width=int(window.width),height=int(window.height),transform=ds.window_transform(window))
        with rasterio.open(output/f'{case.case_id}_{2021+i}_context{output_suffix}.tif','w',**profile) as dst:
            dst.write(ds.read(window=window));dst.descriptions=ds.descriptions;dst.update_tags(**ds.tags())
    return {**paths,'window':[c0,r0,c1-c0,r1-r0],'bounds_utm':list(bounds),'detail_bounds_utm':list(detail),
            'shared_rgb_stretch_dn_2_98_percent':stretch,'display_only_transform':'shared per-channel linear DN stretch; raw crop TIFF unchanged'}


def main(argv:Sequence[str]|None=None)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'config/paths_and_constants.yaml')
    p.add_argument('--controls-dir',type=Path,required=True);p.add_argument('--images',type=Path,nargs=2,required=True)
    p.add_argument('--predictions',type=Path,nargs=4,required=True,help='Order:2021PICF,2022PICF,2021RAW8,2022RAW8')
    p.add_argument('--cloud-mask',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--crop-dir',type=Path,required=True);p.add_argument('--near-positive-n',type=int,default=8)
    p.add_argument('--zero-n',type=int,default=4);p.add_argument('--seed',type=int,default=731)
    p.add_argument('--overwrite',action='store_true')
    args=p.parse_args(argv);logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    resolve=lambda x:x if x.is_absolute() else ROOT/x
    out=resolve(args.output_dir);crops=resolve(args.crop_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);crops.mkdir(parents=True,exist_ok=True)
    config=yaml.safe_load(resolve(args.config).read_text());controls=resolve(args.controls_dir)
    central=gpd.read_file(controls/'threshold_0p2/all_controls.geojson').sort_values('source_id')
    high=gpd.read_file(controls/'threshold_0p3/all_controls.geojson').set_index('source_id')
    eligible=central[central.zone.isin(['zone1','zone2'])].copy()
    if central.crs!=config['crs']:raise ValueError('Control CRS mismatch')
    eligible['zone_0p2']=eligible.zone
    eligible['zone_0p3']=eligible.source_id.map(high.zone)
    with ExitStack() as stack:
        images=[stack.enter_context(rasterio.open(resolve(x))) for x in args.images]
        predictions=[stack.enter_context(rasterio.open(resolve(x))) for x in args.predictions]
        cloud=stack.enter_context(rasterio.open(resolve(args.cloud_mask)))
        ref=images[0];grid=lambda ds:(ds.crs,ds.transform,ds.shape)
        if any(grid(ds)!=grid(ref) for ds in images+predictions+[cloud]):raise ValueError('Image/prediction/cloud grid mismatch')
        if any(ds.descriptions[:3]!=('red','green','blue') for ds in images):raise ValueError('Unexpected optical band mapping')
        rows=[]
        for pos,(_,row) in enumerate(eligible.iterrows()):
            stats=feature_measurement(row.geometry,predictions,cloud)
            rows.append({'source_id':row.source_id,'zone_0p2':row.zone_0p2,'zone_0p3':row.zone_0p3,
                         'easting_m':row.geometry.centroid.x,'northing_m':row.geometry.centroid.y,**stats})
            if pos%1000==0:LOG.info('Census %d/%d',pos,len(eligible))
        census=pd.DataFrame(rows);census.to_csv(out/'feature_exceedance_census.csv',index=False)
        cases=select_cases(census,args.near_positive_n,args.zero_n,args.seed)
        lookup=eligible.set_index('source_id');metadata=[]
        for case in cases.itertuples():
            rendered=render_case(case,lookup.loc[case.source_id].geometry,images,predictions,cloud,crops)
            metadata.append({**case._asdict(),**rendered});LOG.info('Rendered %s (%s)',case.case_id,case.selection_stratum)
    cases.to_csv(out/'selected_cases.csv',index=False)
    main_cases=main_review_subset(cases)
    main_cases.to_csv(out/'main_review_cases.csv',index=False)
    render_montages(main_cases.case_id.tolist(),crops)
    (out/'review_manifest.json').write_text(json.dumps({'seed':args.seed,'cases':metadata,
        'main_review_case_ids':main_cases.case_id.tolist(),
        'main_review_protocol':'All far >2m plus all central far >1m; 4 random near >2m and 3 random near no>1m; original IDs unchanged; remaining cases supplemental.',
        'inputs':{'images':[str(resolve(x)) for x in args.images],'predictions':[str(resolve(x)) for x in args.predictions],'cloud':str(resolve(args.cloud_mask))},
        'selection':'Census all central/high-threshold far >1m; independent seeded SRS of central near >2m and near no>1m. No causal extrapolation from mixed selected cases.',
        'review_instructions':'Inspect blind optical panels before overlay panels. Record surface/canopy visibility, shadows, footprint mismatch and unresolved ambiguity. Visual consistency is not measured canopy height or causal attribution.',
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2,default=str))
    return 0

if __name__=='__main__':raise SystemExit(main())
