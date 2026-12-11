"""Recalculate descriptive reviewer analyses from immutable saved evidence only."""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[3] / 'reports/role3/paper/comparisons'
ROOT = next(p for p in Path(__file__).resolve().parents if (p/'config/paths_and_constants.yaml').is_file() and (p/'src').is_dir())
os.environ['MPLCONFIGDIR'] = str(BASE / '.mplconfig')
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

RQ2 = Path('reports/role3/RQ2/delivery')
RQ1 = Path('reports/role3/RQ1')
LOG = logging.getLogger(__name__)


def fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """OLS with intercept: descriptive Y on X, neither variable is truth."""
    xc = x-x.mean()
    slope = float(xc @ (y-y.mean()) / (xc @ xc))
    intercept = float(y.mean()-slope*x.mean())
    r2 = float(1-np.sum((y-intercept-slope*x)**2)/np.sum((y-y.mean())**2))
    return slope, intercept, r2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/paths_and_constants.yaml')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if (BASE/'RQ2_REGRESSION_RESULTS.csv').exists() and not args.overwrite:
        parser.error('Outputs exist; pass --overwrite to replace only reviewer analyses.')
    config = yaml.safe_load(args.config.read_text())
    gsd = float(config['model']['target_gsd_m'])
    source_paths = [args.config, ROOT/'data/vectors/grozavesti_crowns.geojson']
    crowns = gpd.read_file(source_paths[-1])
    if crowns.crs.to_string() != config['crs']:
        raise ValueError('Crown CRS differs from configured metric CRS; no silent reprojection.')
    if len(crowns)!=661 or crowns.crown_id.isna().any() or not crowns.crown_id.is_unique:
        raise ValueError('Expected 661 unique nonmissing crown IDs.')
    if not (crowns.is_valid & ~crowns.is_empty & crowns.geom_type.eq('Polygon')).all():
        raise ValueError('Empty, invalid or unsupported crown geometries; no repair applied.')
    crowns['area_m2'] = crowns.area
    crowns['centroid_east_m'] = crowns.centroid.x
    crowns['centroid_north_m'] = crowns.centroid.y
    edges = np.quantile(crowns.area_m2, [0,.25,.5,.75,1], method='linear')
    if not (np.diff(edges)>0).all():
        raise ValueError('Tied quartile boundaries require an explicit grouping decision.')
    crowns['area_quartile'] = pd.cut(crowns.area_m2, edges, labels=['Q1','Q2','Q3','Q4'], include_lowest=True)
    crowns['area_equivalent_0p60_cells'] = crowns.area_m2/gsd**2
    c = crowns[['centroid_east_m','centroid_north_m']].to_numpy()
    ii,jj = np.triu_indices(len(c),1)
    distances = np.linalg.norm(c[ii]-c[jj],axis=1)
    regressions, strata, spatial, blocks, boot, joined = [], [], [], [], [], []
    figdir = BASE/'RQ2_REGRESSION_FIGURES'
    figdir.mkdir(exist_ok=True)
    for sensor,native in [('pleiades',.30),('spot7',1.50)]:
        path=ROOT/RQ2/sensor/'paired_crown_sensitivity.csv'; source_paths.append(path)
        t=pd.read_csv(path)
        if t.crown_id.isna().any() or not t.crown_id.is_unique or set(t.crown_id)!=set(crowns.crown_id):
            raise ValueError(f'{path}: ID mismatch/duplicate/missing')
        if not (t.resolution_a_m.eq(native)&t.resolution_b_m.eq(gsd)&t.paired_count.eq(1)).all():
            raise ValueError('Unexpected pair orientation or paired_count.')
        t=crowns.drop(columns='geometry').merge(t,on='crown_id',validate='one_to_one')
        valid=np.isfinite(t.median_height_a_m)&np.isfinite(t.median_height_b_m)&t.valid_pixel_count_a.gt(0)&t.valid_pixel_count_b.gt(0)&t.valid_pixel_fraction_a.gt(0)&t.valid_pixel_fraction_b.gt(0)
        x=t.loc[valid,'median_height_a_m'].to_numpy();y=t.loc[valid,'median_height_b_m'].to_numpy();d=y-x
        np.testing.assert_allclose(d,t.loc[valid,'median_height_difference_b_minus_a_m'],rtol=0,atol=1e-12)
        t['valid_pair']=valid;t['difference_m']=t.median_height_b_m-t.median_height_a_m;t['sensor']=sensor
        joined.append(t)
        slope,intercept,r2=fit(x,y)
        ai,aj=np.triu_indices(len(x),1);dx=x[aj]-x[ai];keep=dx!=0
        robust_slope=float(np.median((y[aj]-y[ai])[keep]/dx[keep]))
        robust_intercept=float(np.median(y-robust_slope*x))
        row=dict(sensor=sensor,x_native_gsd_m=native,y_gsd_m=gsd,n_records=len(t),n_valid_pairs=int(valid.sum()),n_excluded=int((~valid).sum()),slope=slope,intercept_m=intercept,r_squared=r2,theil_sen_slope=robust_slope,theil_sen_joint_intercept_m=robust_intercept,mean_difference_m=d.mean(),median_difference_m=np.median(d),sd_difference_m=d.std(ddof=1),q25_difference_m=np.quantile(d,.25),q75_difference_m=np.quantile(d,.75),mean_absolute_disagreement_m=np.mean(abs(d)),rms_disagreement_m=np.sqrt(np.mean(d*d)),positive=int((d>0).sum()),negative=int((d<0).sum()),zero=int((d==0).sum()),source=str(path.relative_to(ROOT)))
        for side in ['a','b']:
            for field in ['valid_pixel_count','valid_pixel_fraction']:
                v=t.loc[valid,f'{field}_{side}'];row.update({f'{field}_{side}_min':v.min(),f'{field}_{side}_median':v.median(),f'{field}_{side}_max':v.max(),f'{field}_{side}_sum':v.sum()})
        row['area_difference_rank_correlation_descriptive']=t.loc[valid,'area_m2'].rank().corr(pd.Series(d,index=t.index[valid]).rank())
        regressions.append(row)
        for k,label in enumerate(['Q1','Q2','Q3','Q4']):
            a=t[t.area_quartile.eq(label)];v=a[a.valid_pair];delta=v.difference_m
            s=dict(sensor=sensor,area_quartile=label,lower_boundary_m2=edges[k],upper_boundary_m2=edges[k+1],boundary_rule='[lower,upper]' if k==0 else '(lower,upper]',n_crowns=len(a),n_valid_pairs=len(v),area_min_m2=a.area_m2.min(),area_max_m2=a.area_m2.max(),area_median_m2=a.area_m2.median(),mean_difference_m=delta.mean(),median_difference_m=delta.median(),sd_difference_m=delta.std(ddof=1),q25_difference_m=delta.quantile(.25),q75_difference_m=delta.quantile(.75),iqr_difference_m=delta.quantile(.75)-delta.quantile(.25),positive=int((delta>0).sum()),negative=int((delta<0).sum()),zero=int((delta==0).sum()))
            for f in ['area_equivalent_0p60_cells','valid_pixel_count_a','valid_pixel_count_b']:
                s.update({f'{f}_min':a[f].min(),f'{f}_median':a[f].median(),f'{f}_max':a[f].max()})
            strata.append(s)
        if not valid.all():
            raise ValueError('Spatial diagnostic expects complete inventory; revise pair-distance indexing if missing.')
        z=d-d.mean()
        for lo in np.arange(0,distances.max(),25):
            m=(distances>=lo)&(distances<lo+25)
            if m.any():spatial.append(dict(sensor=sensor,distance_lower_m=lo,distance_upper_m=lo+25,n_pairs=int(m.sum()),semivariance_m2=np.mean((d[ii[m]]-d[jj[m]])**2)/2,centered_product_over_variance=np.mean(z[ii[m]]*z[jj[m]])/np.var(d),global_variance_m2=np.var(d)))
        widths=[125,150,200,250] if sensor=='pleiades' else [50,75,100]
        for width in widths:
            for offset in [0,.5]:
                labels=np.floor((c-c.min(axis=0))/width+offset).astype(int)
                _,inv,counts=np.unique(labels,axis=0,return_inverse=True,return_counts=True)
                blocks.append(dict(sensor=sensor,block_width_m=width,origin_offset_fraction=offset,n_occupied_blocks=len(counts),size_effective_blocks=counts.sum()**2/np.sum(counts**2),min_crowns_per_block=counts.min(),max_crowns_per_block=counts.max(),bootstrap_run=sensor=='spot7'))
                if sensor=='spot7':
                    rng=np.random.default_rng(20261211)
                    stats=[]
                    for _ in range(2000):
                        draw=rng.integers(0,len(counts),len(counts));weights=np.bincount(draw,minlength=len(counts))[inv]
                        mx=np.average(x,weights=weights);my=np.average(y,weights=weights)
                        bs=np.sum(weights*(x-mx)*(y-my))/np.sum(weights*(x-mx)**2)
                        stats.append([np.average(d,weights=weights),bs,my-bs*mx])
                    for j,name in enumerate(['mean_difference_m','slope','intercept_m']):
                        low,high=np.quantile(np.array(stats)[:,j],[.025,.975])
                        boot.append(dict(sensor=sensor,block_width_m=width,origin_offset_fraction=offset,n_bootstrap=2000,seed=20261211,statistic=name,percentile_2p5=low,percentile_97p5=high,interpretation='conditional within-park block-resampling sensitivity; not population CI'))
        fig,ax=plt.subplots(1,2,figsize=(10,4.5))
        q=ax[0].scatter(x,y,c=t.loc[valid,'area_m2'],s=13,alpha=.65,cmap='viridis')
        low=min(x.min(),y.min(),0);high=max(x.max(),y.max())*1.04;line=np.array([low,high])
        ax[0].plot(line,line,'k--',label='1:1 equality');ax[0].plot(line,intercept+slope*line,color='red',label=f'OLS: Y={intercept:.3f}+{slope:.3f}X\nR²={r2:.3f}; n={len(x)}')
        ax[0].set(xlim=(low,high),ylim=(low,high),xlabel=f'Native {native:.2f} m input: crown median (m)',ylabel='0.60 m input: crown median (m)');ax[0].set_aspect('equal');ax[0].legend(fontsize=8);fig.colorbar(q,ax=ax[0],label='Polygon area (m²)')
        ax[1].scatter(intercept+slope*x,y-intercept-slope*x,s=12,alpha=.55);ax[1].axhline(0,color='k',ls='--');ax[1].set(xlabel='Fitted product prediction (m)',ylabel='Regression residual (m)',title='Descriptive residual diagnostic')
        fig.suptitle(f'{sensor}: paired products; neither is ground truth');fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(figdir/f'{sensor}_product_regression.{ext}',dpi=300)
        plt.close(fig)
    pd.DataFrame(regressions).to_csv(BASE/'RQ2_REGRESSION_RESULTS.csv',index=False)
    pd.DataFrame(strata).to_csv(BASE/'RQ2_CROWN_AREA_STRATA.csv',index=False)
    pd.concat(joined).to_csv(BASE/'RQ2_CROWN_JOIN_AND_SUPPORT.csv',index=False)
    pd.DataFrame(spatial).to_csv(BASE/'SPATIAL_DISTANCE_DIAGNOSTICS.csv',index=False)
    pd.DataFrame(blocks).to_csv(BASE/'SPATIAL_BLOCK_FEASIBILITY.csv',index=False)
    pd.DataFrame(boot).to_csv(BASE/'SPOT7_CONDITIONAL_BLOCK_BOOTSTRAP.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for col,t in enumerate(joined):
        axes[0,col].boxplot([t.loc[t.area_quartile.eq(q),'difference_m'] for q in ['Q1','Q2','Q3','Q4']],tick_labels=['Q1','Q2','Q3','Q4'],showfliers=True)
        axes[0,col].axhline(0,color='k',ls='--');axes[0,col].set(title=t.sensor.iloc[0],ylabel='0.60 m − native prediction (m)',xlabel='Polygon-area quartile')
        p=axes[1,col].scatter(t.centroid_east_m-c[:,0].min(),t.centroid_north_m-c[:,1].min(),c=t.difference_m,cmap='coolwarm',s=13);axes[1,col].set_aspect('equal');axes[1,col].set(xlabel='Relative easting (m)',ylabel='Relative northing (m)');fig.colorbar(p,ax=axes[1,col],label='Difference (m)')
    fig.tight_layout();fig.savefig(figdir/'area_strata_and_spatial_patterns.png',dpi=300);plt.close(fig)
    horizontal=[]
    for mode in ['unmasked','screened']:
        path=ROOT/RQ1/f'{mode}'/'horizontal_displacement_exploratory.csv';source_paths.append(path)
        h=pd.read_csv(path)
        if set(h.area_id)!=set(f'E{i:02}' for i in range(1,8)) or not h.area_id.is_unique:raise ValueError('Unexpected RQ1 areas')
        for _,r in h.iterrows():
            for cutoff in [.08,.09,.10,.11,.12]:
                finite=np.isfinite(r.peak_correlation) and np.isfinite(r.peak_minus_best_nonadjacent)
                other=finite and r.peak_correlation>=.20 and r.peak_to_sidelobe_ratio>=3 and str(r.search_boundary_hit).lower()=='false' and r.valid_canopy_like_support_at_peak>=1000
                horizontal.append(dict(mode=mode,area_id=r.area_id,margin_cutoff=cutoff,primary=cutoff==.10,peak_correlation=r.peak_correlation,peak_to_sidelobe_ratio=r.peak_to_sidelobe_ratio,peak_minus_best_nonadjacent=r.peak_minus_best_nonadjacent,margin_minus_cutoff=r.peak_minus_best_nonadjacent-cutoff,valid_canopy_like_support_at_peak=r.valid_canopy_like_support_at_peak,support_pixels_max=r.get('support_pixels_max',np.nan),search_boundary_hit=r.search_boundary_hit,coarse_surface_pixel_stride=r.coarse_surface_pixel_stride,search_radius_m=r.search_radius_m,original_status=r.status,original_reason=r.reason,original_margin_threshold=r.ambiguity_margin_threshold,diagnostics_available=finite,other_gates_pass=other,margin_gate_pass=bool(finite and r.peak_minus_best_nonadjacent>=cutoff),all_stored_gates_pass=bool(other and r.peak_minus_best_nonadjacent>=cutoff),interpretation='primary stored decision' if cutoff==.10 else 'post-hoc threshold sensitivity; not accepted displacement',source=str(path.relative_to(ROOT))))
    pd.DataFrame(horizontal).to_csv(BASE/'RQ1_HORIZONTAL_THRESHOLD_SENSITIVITY.csv',index=False)
    source_paths += [ROOT/RQ1/'unmasked/rq1_summary.json',ROOT/'src/role3_audit/13_analyze_rq1_offnadir_predictions.py',ROOT/'src/role2_modeling/04_picf_radiometric_match.py',ROOT/'data/predictions/role2_rq1_delivery/logs/rq1_script04.log',ROOT/'data/processed/picf_roofs_summary.json',ROOT/'data/vectors/picf_roofs.geojson',ROOT/'data/predictions/tree areas for comparison on req1/east_tree_mask_10m.md',ROOT/'data/predictions/tree areas for comparison on req1/east_tree_mask_method/polys.py',ROOT/'data/vectors/role2_rq1_tree_areas/East overlap tree areas (RQ1) - Tree areas.csv',ROOT/'data/vectors/role2_rq1_tree_areas/east_trees_aoi.geojson',ROOT/'data/processed/scene_metadata.csv']
    source_paths += [ROOT/'reports/role3/RQ1/unmasked/picf_ablation_by_area.csv', ROOT/'src/role2_modeling/05_chmv2_sliding_inference.py', ROOT/'paper/main.tex']
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    (BASE/'SOURCE_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (BASE/'RUN_METADATA.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,geopandas=gpd.__version__,matplotlib=matplotlib.__version__,quartile_edges_m2=edges.tolist(),crs=str(crowns.crs),bounds=crowns.total_bounds.tolist(),target_gsd_m=gsd,spatial_pair_count=len(ii)),indent=2)+'\n')
    LOG.info('Wrote paired regressions, area strata, spatial diagnostics and saved-gate sensitivity.')

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    main()
