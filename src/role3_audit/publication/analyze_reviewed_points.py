"""Reproduce exploratory image-point audits and control-subset sensitivity.

Original reviewer exports remain immutable. This analysis uses reviewed image
correspondences, not CHMv2 rasters or independent height references.
"""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import math
import statistics as st
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parents[3] / 'reports/role3/RQ1/points'
ROOT = next(p for p in Path(__file__).resolve().parents if (p/'config/paths_and_constants.yaml').is_file() and (p/'src').is_dir())
SCRIPT = ROOT / 'src/role3_audit/10_measure_offnadir_displacement.py'
FIELDS = ['point_id','feature_class','reference_col','reference_row','comparison_col','comparison_row','quality_status','object_id','reviewer','notes']


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, data: list[dict], fields: list[str]) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(data)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_export(csv_path: Path, json_path: Path, ground: bool = False) -> list[dict[str, str]]:
    data = rows(csv_path); packet = json.loads(json_path.read_text())
    entries = {e['row']['point_id']:e for e in packet['entries']}
    assert len(entries) == len(data) == len({r['point_id'] for r in data})
    for r in data:
        e=entries[r['point_id']]
        assert e['reviewer'] == r['reviewer'] and r['reviewer'].strip()
        assert e['decision'] == r['quality_status']
        if r['quality_status']=='accepted':
            for side in ['reference','comparison']:
                for axis in ['col','row']:
                    v=float(r[f'{side}_{axis}']); assert math.isfinite(v) and v==e['clicks'][side][axis]
            if ground: assert e['groundConfirmed'] is True and r['feature_class']=='ground'
    return data


def main() -> None:
    import rasterio
    config = __import__('yaml').safe_load((ROOT/'config/paths_and_constants.yaml').read_text())
    paths = [BASE/'observations_reviewed.csv',BASE/'point_review.json',BASE/'ground_review/ground_observations_reviewed.csv',BASE/'ground_review/ground_point_review.json']
    original_hashes = {str(p.relative_to(ROOT)):sha(p) for p in paths}
    source=check_export(paths[0],paths[1]);ground=check_export(paths[2],paths[3],True)
    corrected=rows(BASE/'observations_class_corrected.csv')
    for r in corrected:
        original=next(s for s in source if s['point_id']==r['point_id'])
        for k in ['reference_col','reference_row','comparison_col','comparison_row']:
            assert r[k]==original[k]
    # Use the six NEW ground-specific annotations. Supersede original G01.
    # G05 was excluded previously as a spatial duplicate of G03, explicitly.
    crowns=[r for r in corrected if r['point_id'] in ['G02','G03','G04','T01','T02','T03','T04','T05']]
    roof=[r for r in corrected if r['point_id']=='R01']
    remote=[r for r in corrected if r['point_id']=='T06']
    ref=ROOT/'data/processed/kompsat_east_20210729_0p60m.tif';cmp=ROOT/'data/processed/kompsat_east_20220719_0p60m.tif'
    metadata=[]
    for p in [ref,cmp]:
        with rasterio.open(p) as ds:
            assert ds.crs.to_string()==config['crs']
            assert ds.descriptions[:3]==('red','green','blue')
            metadata.append({'path':str(p.relative_to(ROOT)),'crs':str(ds.crs),'transform':list(ds.transform),'shape':[ds.height,ds.width],'nodata':ds.nodata,'descriptions':ds.descriptions,'date':ds.tags().get('date')})
    assert metadata[0]['transform']==metadata[1]['transform']
    out=BASE/'reviewed_analysis';out.mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location('reviewed_displacement',SCRIPT);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    summaries={}
    for name,obs in [('e07_crowns',ground+crowns),('e07_roof',ground+roof),('e05_crown_raw',remote)]:
        directory=out/name
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f'Use a fresh analysis path; existing run: {directory}')
        path=out/f'{name}_observations.csv';write_csv(path,obs,FIELDS)
        summaries[name]=mod.run_audit(reference_image=ref,comparison_image=cmp,observations_csv=path,
            reference_band=1,comparison_band=1,reference_metadata_path=BASE/'2021_metadata.json',
            comparison_metadata_path=BASE/'2022_metadata.json',analysis_crs=config['crs'],output_dir=directory)
    # Independently derive signed vectors from affine differences in stdlib.
    a,b,c,d,e,f,*_=metadata[0]['transform']
    def vector(r: dict[str,str]) -> tuple[float,float]:
        dc=float(r['comparison_col'])-float(r['reference_col']);dr=float(r['comparison_row'])-float(r['reference_row'])
        return a*dc+b*dr,d*dc+e*dr
    gvec={r['point_id']:vector(r) for r in ground}
    tx=st.median(v[0] for v in gvec.values());ty=st.median(v[1] for v in gvec.values())
    perpoint=[]
    for r in ground+crowns+roof+remote:
        x,y=vector(r);is_remote=r['point_id']=='T06'
        perpoint.append({'point_id':r['point_id'],'kind':('ground' if r in ground else 'roof' if r in roof else 'crown'),
            'site':'E05' if is_remote else 'E07','raw_east_m':x,'raw_north_m':y,'raw_magnitude_m':math.hypot(x,y),
            'corrected_east_m':None if is_remote else x-tx,'corrected_north_m':None if is_remote else y-ty,
            'corrected_magnitude_m':None if is_remote else math.hypot(x-tx,y-ty)})
    for name in ['e07_crowns','e07_roof','e05_crown_raw']:
        saved=rows(out/name/'paired_observation_displacements.csv')
        for s in saved:
            q=next(r for r in perpoint if r['point_id']==s['point_id'])
            for key in ['east','north']:
                axis='dx' if key=='east' else 'dy'
                assert math.isclose(float(s[f'raw_{axis}_m']),q[f'raw_{key}_m'],abs_tol=1e-8)
                if name!='e05_crown_raw': assert math.isclose(float(s[f'ground_corrected_{axis}_m']),q[f'corrected_{key}_m'],abs_tol=1e-8)
    write_csv(out/'independently_checked_vectors.csv',perpoint,list(perpoint[0]))
    subsets={'all_six':list(gvec),'roundabout_and_access_GC01_GC04':['GC01','GC02','GC03','GC04']}
    subsets.update({f'leave_out_{k}':[i for i in gvec if i!=k] for k in gvec})
    sensitivity=[]
    for name,ids in subsets.items():
        gx=st.median(gvec[k][0] for k in ids);gy=st.median(gvec[k][1] for k in ids)
        cv=[(vector(r)[0]-gx,vector(r)[1]-gy) for r in crowns]
        sensitivity.append({'controls':name,'n_controls':len(ids),'translation_east_m':gx,'translation_north_m':gy,
            'crown_component_median_east_m':st.median(x for x,y in cv),'crown_component_median_north_m':st.median(y for x,y in cv),
            'median_crown_magnitude_m':st.median(math.hypot(x,y) for x,y in cv)})
    write_csv(out/'ground_subset_sensitivity.csv',sensitivity,list(sensitivity[0]))
    # Assumed placement envelopes, not estimated errors or confidence intervals.
    # For <=p pixels per axis per date, raw difference <=2*p*gsd per axis;
    # correcting by another median pair difference doubles that bound.
    envelope=[{'assumed_click_bound_px_per_axis_per_date':p,'raw_axis_bound_m':2*p*.6,
               'ground_corrected_axis_bound_m':4*p*.6,'ground_corrected_vector_bound_m':math.sqrt(2)*4*p*.6} for p in [.5,1,2]]
    write_csv(out/'assumed_placement_envelopes.csv',envelope,list(envelope[0]))
    validity={}
    for name in summaries:
        folder=out/name;doc=json.loads((folder/'displacement_vectors.geojson').read_text())
        assert doc['crs']['properties']['name']==config['crs']
        assert len(doc['features'])==summaries[name]['accepted_count']
        for feat in doc['features']:
            assert feat['geometry']['type']=='LineString'
            assert all(math.isfinite(v) for point in feat['geometry']['coordinates'] for v in point)
        validity[name]={'accepted_count':summaries[name]['accepted_count'],'vector_features':len(doc['features']),'output_crs':config['crs']}
    for p in paths: assert sha(p)==original_hashes[str(p.relative_to(ROOT))]
    result={'input_exports_consistency':'PASS','input_sha256':original_hashes,'script_sha256':sha(SCRIPT),'analysis_script_sha256':sha(Path(__file__)),
        'grid_metadata':metadata,'cases':summaries,'control_subset_sensitivity':sensitivity,'assumed_placement_envelopes':envelope,
        'independent_affine_vector_check':'PASS: all rows agree within 1e-8 m','output_checks':validity,
        'decisions':['Original reviewer exports unchanged','Use new GC01-GC06 ground controls only; original G01 superseded','G02-G05 reclassified as crowns by user confirmation; G05 excluded as near-duplicate of G03','8 unique E07 crown pairs; roof R01 evaluated separately; remote E05 T06 raw only'],
        'limitations':['Post-hoc selected landmarks in one small locality, not representative or causal inference','Six ground points share several traffic islands and are not six independent sites','Older crown UI did not record browser dimensions; coordinate border effect and placement repeatability uncalibrated','Same-crown notes do not independently establish identical anatomical landmark; shadow/occlusion/date effects remain','No new model inference or height accuracy evidence; correction is not applied to any imagery or predictions']}
    (out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'translation_m':[tx,ty],'cases':{k:{'accepted':v['accepted_count'],'ground':v['ground_raw_displacement']['n'],'elevated':v['elevated_raw_apparent_displacement']['n'],'raw':v['elevated_raw_apparent_displacement'],'corrected':v['elevated_ground_corrected_relative_displacement']} for k,v in summaries.items()},'subset_sensitivity':sensitivity},indent=2))


if __name__=='__main__':
    main()
