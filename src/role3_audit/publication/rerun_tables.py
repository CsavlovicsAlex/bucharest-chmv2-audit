"""Targeted saved-product sensitivity; never writes original scientific evidence."""
from __future__ import annotations
import argparse,hashlib,json,logging,os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'.mplconfig')
import numpy as np
import pandas as pd
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'config/paths_and_constants.yaml').is_file() and (p/'src').is_dir())
B=ROOT / 'reports/role3/paper/sensitivity'
R1=ROOT/'reports/role3/RQ1'
LOG=logging.getLogger(__name__)
# Selection audit: cands.py sorts rounded area_ha descending, stable at ties;
# polys.py selects candidate ranks [5,16,10,17,12] by contextual judgment.
SELECTED_RANKS=[5,16,10,17,12]


def summarize(t: pd.DataFrame, threshold: int, group: str) -> dict:
 d=t.difference_m.to_numpy();w=t.valid_pixel_count_a.to_numpy()
 return dict(threshold_min_spot_native_cells=threshold,group=group,n=len(d),mean_difference_m=d.mean() if len(d) else np.nan,median_difference_m=np.median(d) if len(d) else np.nan,sd_difference_m=d.std(ddof=1) if len(d)>1 else np.nan,q25_m=np.quantile(d,.25) if len(d) else np.nan,q75_m=np.quantile(d,.75) if len(d) else np.nan,positive=int((d>0).sum()),negative=int((d<0).sum()),zero=int((d==0).sum()),native_cell_weighted_mean_m=np.average(d,weights=w) if len(d) else np.nan,weight_sum=w.sum())


def crown_tables() -> None:
 t=pd.read_csv(ROOT/'reports/role3/paper/comparisons/RQ2_CROWN_JOIN_AND_SUPPORT.csv')
 out=[];fits=[];boot=[]
 for sensor,a in t.groupby('sensor',sort=False):
  a=a.sort_values('crown_id');x=a.median_height_a_m.to_numpy();y=a.median_height_b_m.to_numpy();xc=x-x.mean();yc=y-y.mean()
  b=xc@yc/(xc@xc);rev=xc@yc/(yc@yc)
  _,v=np.linalg.eigh(np.cov(x,y,ddof=1));tls=v[1,-1]/v[0,-1]
  fits.append(dict(sensor=sensor,n=len(a),ols_y_on_x_slope=b,ols_y_on_x_intercept_m=y.mean()-b*x.mean(),ols_x_on_y_slope=rev,ols_x_on_y_intercept_m=x.mean()-rev*y.mean(),reverse_as_y_on_x_slope=1/rev,reverse_as_y_on_x_intercept_m=-(x.mean()-rev*y.mean())/rev,tls_y_on_x_slope=tls,tls_intercept_m=y.mean()-tls*x.mean(),deming_variance_ratio_y_over_x=1,assumption='equal error variances in metre units; hypothetical, not estimated from truth'))
  if sensor=='spot7':
   for threshold in [0,10,20]:
    keep=a[a.valid_pixel_count_a>=threshold]
    for group,g in [('pooled',keep),*[(q,keep[keep.area_quartile==q]) for q in ['Q1','Q2','Q3','Q4']]]:out.append(summarize(g,threshold,group))
  c=a[['centroid_east_m','centroid_north_m']].to_numpy();d=y-x
  for width in ([125,150] if sensor=='pleiades' else [50,75,100]):
   for offset in [0,.5]:
    _,inv,counts=np.unique(np.floor((c-c.min(axis=0))/width+offset),axis=0,return_inverse=True,return_counts=True)
    for seed in ([20261211] if sensor=='pleiades' else [20261211,20261212,20261213]):
     rng=np.random.default_rng(seed);stats=[]
     for _ in range(2000):
      draws=rng.integers(0,len(counts),len(counts));w=np.bincount(draws,minlength=len(counts))[inv]
      mx=np.average(x,weights=w);my=np.average(y,weights=w);s=np.sum(w*(x-mx)*(y-my))/np.sum(w*(x-mx)**2)
      stats.append([np.average(d,weights=w),s,my-s*mx])
     for j,name in enumerate(['mean_difference_m','slope','intercept_m']):
      lo,hi=np.quantile(np.asarray(stats)[:,j],[.025,.975]);boot.append(dict(sensor=sensor,block_width_m=width,origin_offset_fraction=offset,seed=seed,primary_seed=seed==20261211,n_replicates=2000,n_blocks=len(counts),size_imbalance_equivalent_blocks=counts.sum()**2/sum(counts**2),statistic=name,percentile_2p5=lo,percentile_97p5=hi,interpretation='unstable conditional sensitivity; not population CI'))
 pd.DataFrame(out).to_csv(B/'M5_SUPPORT_THRESHOLDS.csv',index=False);pd.DataFrame(fits).to_csv(B/'M6_REGRESSION_DIRECTIONS_TLS.csv',index=False)
 boot=pd.DataFrame(boot);boot.to_csv(B/'M4_BLOCK_SEEDS_AND_PLEIADES.csv',index=False)
 primary=pd.read_csv(ROOT/'reports/role3/paper/comparisons/SPOT7_CONDITIONAL_BLOCK_BOOTSTRAP.csv')
 new=boot[(boot.sensor=='spot7')&(boot.seed==20261211)]
 compare=primary.merge(new,on=['sensor','block_width_m','origin_offset_fraction','statistic'],suffixes=('_old','_new'),validate='one_to_one')
 for k in ['percentile_2p5','percentile_97p5']:np.testing.assert_allclose(compare[k+'_old'],compare[k+'_new'],rtol=0,atol=1e-12)
 variations=[]
 for keys,g in boot[boot.sensor=='spot7'].groupby(['block_width_m','origin_offset_fraction','statistic']):
  variations.append(dict(zip(['block_width_m','origin_offset_fraction','statistic'],keys))|{f'{p}_min':g[p].min() for p in ['percentile_2p5','percentile_97p5']}|{f'{p}_max':g[p].max() for p in ['percentile_2p5','percentile_97p5']}|{f'{p}_range':g[p].max()-g[p].min() for p in ['percentile_2p5','percentile_97p5']})
 pd.DataFrame(variations).to_csv(B/'M4_SPOT_SEED_VARIATION.csv',index=False)


def horizontal(exclusion_radii_m: list[float]) -> None:
 import geopandas as gpd
 import rasterio
 from rasterio.features import geometry_mask
 source=ROOT/'src/role3_audit/13_analyze_rq1_offnadir_predictions.py'
 content=source.read_text();digest=hashlib.sha256(source.read_bytes()).hexdigest()
 saved=json.loads((R1/'unmasked/rq1_provenance.json').read_text())
 if digest!=saved['script_sha256']:raise ValueError('Current correlation source differs from recorded source hash')
 # Instrument only the returned diagnostics; scoring/search/masks are unchanged.
 instrumented=content.replace("'surface':surface.tolist()}","'surface':surface.tolist(),'fine_candidates':fine,'coarse_peak_dx':coarse_dx,'coarse_peak_dy':coarse_dy}")
 assert instrumented!=content
 ns={'__name__':'horizontal_review_instrumentation','__file__':str(source)};exec(compile(instrumented,str(source),'exec'),ns)
 areas=gpd.read_file(ROOT/'data/vectors/role2_rq1_tree_areas/east_trees_aoi.geojson')
 p=ROOT/'data/predictions/role2_rq1_delivery';out=[];coarse=[];checks=[]
 with rasterio.open(p/'kompsat_east_20210729_0p60m_picf_chmv2.tif') as ref,rasterio.open(p/'kompsat_east_20220719_0p60m_picf_chmv2.tif') as target,rasterio.open(ROOT/'data/predictions/tree areas for comparison on req1/east_tree_mask_10m.tif') as mask:
  for _,area in areas.iterrows():
   a,va,_=ns['_read_area'](ref,area.geometry);b,vb,_=ns['_read_area'](target,area.geometry);w=ns['area_window'](ref,area.geometry)
   inside=geometry_mask([area.geometry.__geo_interface__],out_shape=a.shape,transform=ref.window_transform(w),invert=True)
   for mode in ['unmasked','screened']:
    LOG.info('M1 repeat correlation %s %s',mode,area.area_id)
    vegetation=ns['read_aligned_vegetation_mask'](mask,ref,w)==1 if mode=='screened' else None
    r=ns['correlation'](a,b,va&vb,va&vb,inside,ref.transform,max_shift_px=50,threshold_m=2.,min_pixels=1000,vegetation_ref=vegetation,vegetation_target=vegetation)
    original=pd.read_csv(R1/f'{mode}'/'horizontal_displacement_exploratory.csv').set_index('area_id').loc[area.area_id]
    finite='fine_candidates' in r
    if finite:
     for key in ['peak_correlation','peak_to_sidelobe_ratio','peak_minus_best_nonadjacent','diagnostic_peak_shift_col_px','diagnostic_peak_shift_row_px','valid_canopy_like_support_at_peak']:
      np.testing.assert_allclose(r[key],original[key],rtol=0,atol=1e-10)
     np.savez_compressed(B/f'M1_FINE_{mode}_{area.area_id}.npz',candidates=np.asarray(r['fine_candidates']),columns=np.array(['correlation','dx_px','dy_px','support_count']))
     dx=r['diagnostic_peak_shift_col_px'];dy=r['diagnostic_peak_shift_row_px'];fine=np.asarray(r['fine_candidates']);distance=np.hypot(fine[:,1]-dx,fine[:,2]-dy)*.6
    else:assert r['reason']==original.reason
    checks.append(dict(mode=mode,area_id=area.area_id,original_diagnostics_reproduced=True,status=r['status']))
    for radius in exclusion_radii_m:
     competitors=fine[distance>radius+1e-12] if finite else np.empty((0,4))
     margin=r['peak_correlation']-competitors[:,0].max() if len(competitors) else np.nan
     other=finite and r['peak_correlation']>=.2 and r['peak_to_sidelobe_ratio']>=3 and not r['search_boundary_hit'] and r['valid_canopy_like_support_at_peak']>=1000
     out.append(dict(mode=mode,area_id=area.area_id,exclusion_radius_m=radius,competitor_metric='Euclidean distance > radius from refined integer peak',n_competitors=len(competitors),margin=margin,margin_threshold=.1,other_gates_pass=other,all_gates_pass=bool(other and np.isfinite(margin) and margin>=.1),status='evaluated' if len(competitors) else ('no_competitor_in_local_window' if finite else r['reason']),local_window_max_axis_span_m=4.8,local_window_max_points_per_axis=9,original_margin=original.peak_minus_best_nonadjacent))
    if finite:
     with np.load(R1/f'{mode}'/f'correlation_surface_{area.area_id}.npz') as z:surface=z['correlation'];step=float(z['stride_px'])*float(z['pixel_size_m'])
     cy,cx=np.unravel_index(np.nanargmax(surface),surface.shape);yy,xx=np.indices(surface.shape);dist=np.hypot(xx-cx,yy-cy)*step
     radial=np.hypot(xx-surface.shape[1]//2,yy-surface.shape[0]//2)*step
     assert not np.any(np.isfinite(surface)&(radial>30+1e-9))
     for radius in exclusion_radii_m:
      comp=surface[(dist>radius+1e-12)&np.isfinite(surface)];margin=float(surface[cy,cx]-comp.max()) if len(comp) else np.nan
      coarse.append(dict(mode=mode,area_id=area.area_id,exclusion_radius_m=radius,coarse_peak_correlation=surface[cy,cx],coarse_margin=margin,n_competitors=len(comp),coarse_margin_gate_pass=bool(margin>=.1),interpretation='full coarse surface only; different sampling and competitor set, not original fine-gate acceptance'))
 pd.DataFrame(out).to_csv(B/'M1_LOCAL_MARGIN_RADII.csv',index=False);pd.DataFrame(coarse).to_csv(B/'M1_COARSE_MARGIN_RADII.csv',index=False)
 (B/'M1_BASELINE_REPRODUCTION.json').write_text(json.dumps(checks,indent=2)+'\n')


def main() -> None:
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--part',choices=['crowns','horizontal'],required=True);p.add_argument('--exclusion-radii-m',type=float,nargs='+',default=[1,3,5,10]);args=p.parse_args()
 if args.part=='crowns':crown_tables()
 else:horizontal(args.exclusion_radii_m)

if __name__=='__main__':
 logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s');main()
