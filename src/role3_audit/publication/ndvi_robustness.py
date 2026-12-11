"""Read-only NDVI-only robustness over full East image overlap; no height selection."""
from __future__ import annotations
from contextlib import ExitStack
import hashlib,json,logging
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'config/paths_and_constants.yaml').is_file() and (p/'src').is_dir())
B=ROOT / 'reports/role3/paper/sensitivity'
LOG=logging.getLogger(__name__)


def main() -> None:
 with ExitStack() as stack:
  images=[stack.enter_context(rasterio.open(ROOT/f'data/processed/kompsat_east_{date}_0p60m.tif')) for date in ['20210729','20220719']]
  cloud=stack.enter_context(rasterio.open(ROOT/'data/processed/kompsat_east_20220719_0p60m_cloudmask.tif'))
  pred={f'{year}_{mode}':stack.enter_context(rasterio.open(ROOT/f'data/predictions/role2_rq1_delivery/kompsat_east_{date}_0p60m_{mode}_chmv2.tif')) for year,date in [(2021,'20210729'),(2022,'20220719')] for mode in ['picf','raw8']}
  for s in [*images,cloud,*pred.values()]:
   if (s.crs,s.transform,s.shape)!=(images[0].crs,images[0].transform,images[0].shape):raise ValueError('Grid/CRS mismatch')
  assert images[0].descriptions==images[1].descriptions==('red','green','blue','nir')
  if images[0].crs.to_epsg()!=32635 or images[0].res!=(.6,.6):raise ValueError('Unexpected metric grid')
  height,width=images[0].shape;ch,cw=height//16,width//16;valid=np.ones((ch,cw),bool);green=valid.copy();cloudy=np.zeros_like(valid)
  for row in range(0,ch,16):
   nr=min(16,ch-row);window=Window(0,row*16,cw*16,nr*16)
   for im in images:
    means=[];allvalid=np.ones((nr,cw),bool)
    for band in range(1,5):
     a=im.read(band,window=window,masked=True);vals=a.filled(0).astype(np.float32)
     means.append(vals.reshape(nr,16,cw,16).mean(axis=(1,3)))
     allvalid&=(~np.ma.getmaskarray(a)).reshape(nr,16,cw,16).all(axis=(1,3))
    valid[row:row+nr]&=allvalid&np.minimum.reduce(means).astype(float).__gt__(500)
    red,nir=means[0],means[3];ndvi=(nir-red)/(nir+red+1e-6)
    green[row:row+nr]&=ndvi>.35
   a=cloud.read(1,window=window);cloudy[row:row+nr]=(a.reshape(nr,16,cw,16)>0).any(axis=(1,3))
  padded=np.pad(cloudy,2,constant_values=False);excluded=np.zeros_like(cloudy)
  for dy in range(5):
   for dx in range(5):excluded|=padded[dy:dy+ch,dx:dx+cw]
  selected=valid&green&~excluded
  np.savez_compressed(B/'M2_NDVI_ONLY_COARSE_MASK.npz',selected=selected,valid=valid,ndvi_both=green,cloud_exclusion=excluded)
  metrics={mode:dict(n=0,sum_d=0.,sum_d2=0.,positive=0,negative=0,zero=0) for mode in ['picf','raw8']};selected_pixels=0
  for row in range(0,ch,16):
   nr=min(16,ch-row);window=Window(0,row*16,cw*16,nr*16)
   mask=np.repeat(np.repeat(selected[row:row+nr],16,axis=0),16,axis=1);selected_pixels+=int(mask.sum())
   if not mask.any():continue
   arrays={k:s.read(1,window=window,masked=True) for k,s in pred.items()};common=mask.copy()
   for a in arrays.values():common&=~np.ma.getmaskarray(a)&np.isfinite(a.data)
   for mode in metrics:
    d=arrays[f'2022_{mode}'].data[common].astype(np.float64)-arrays[f'2021_{mode}'].data[common].astype(np.float64)
    m=metrics[mode];m['n']+=len(d);m['sum_d']+=d.sum();m['sum_d2']+=np.dot(d,d);m['positive']+=int((d>0).sum());m['negative']+=int((d<0).sum());m['zero']+=int((d==0).sum())
   LOG.info('NDVI-only support row %d/%d',row,ch)
  output=[]
  for mode,m in metrics.items():
   if not m['n']:raise ValueError('No common support')
   output.append(dict(mode=mode,selected_coarse_cells=int(selected.sum()),selected_pixel_count=selected_pixels,common_valid_pixels=m['n'],common_valid_area_m2=m['n']*.36,mean_difference_m=m['sum_d']/m['n'],rms_disagreement_m=np.sqrt(m['sum_d2']/m['n']),positive=m['positive'],negative=m['negative'],zero=m['zero'],selection='both-date block-mean NDVI >0.35; no height input, no component selection'))
  pd.DataFrame(output).to_csv(B/'M2_NDVI_ONLY_ROBUSTNESS.csv',index=False)
  meta=dict(image_paths=[s.name for s in images],prediction_paths={k:s.name for k,s in pred.items()},crs=str(images[0].crs),transform=list(images[0].transform),shape=[height,width],coarse_shape=[ch,cw],coarse_spacing_m=9.6,discarded_edge_rows=height-ch*16,discarded_edge_cols=width-cw*16,valid_rule='all pixels unmasked in all four image bands in both dates AND all per-band coarse means >500 DN',ndvi_rule='NDVI of block-mean Red/NIR, >0.35 both dates; DN not reflectance',cloud_rule='any flagged 2022 cloud pixel per 16x16 cell, square dilation by 2 coarse cells, no wraparound',comparison_support='intersection of valid finite values of all four predictions; no height threshold',selected_cells=int(selected.sum()),stable_surface_control=False)
  (B/'M2_METHODS_METADATA.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
 logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s');main()
