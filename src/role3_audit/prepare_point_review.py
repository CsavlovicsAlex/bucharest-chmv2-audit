"""Create a local, offline paired-image point annotation page for Script 10.

Candidate coordinates locate image chips; they are not accepted observations.
Only original imagery is read. The exported CSV is reviewed input, not an
independent height reference or proof of stable tree anatomy between dates.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import logging
import math
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import rasterio
from rasterio.windows import Window
import yaml

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ["point_id", "feature_class", "reference_col", "reference_row",
          "comparison_col", "comparison_row", "quality_status", "object_id", "reviewer", "notes"]


def resolve(value: str | Path) -> Path:
    """Resolve user/config paths from the repository root."""
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def make_chip(ds: rasterio.DatasetReader, col: float, row: float, size: int) -> dict:
    """Render labelled RGB data; zero-based integer coordinates are pixel centres."""
    if ds.descriptions[:3] != ("red", "green", "blue"):
        raise ValueError(f"Expected verified Red/Green/Blue band descriptions: {ds.name}")
    if not all(math.isfinite(v) for v in (col, row)):
        raise ValueError("Candidate coordinates must be finite")
    c = math.floor(col + .5) - size // 2
    r = math.floor(row + .5) - size // 2
    if c < 0 or r < 0 or c + size > ds.width or r + size > ds.height:
        raise ValueError(f"Candidate chip crosses imagery boundary at {col}, {row}: {ds.name}")
    win = Window(c, r, size, size)
    rgb = ds.read([1, 2, 3], window=win).transpose(1, 2, 0).astype(float)
    valid = np.all(ds.read_masks([1, 2, 3], window=win) > 0, axis=0)
    if not valid.any():
        raise ValueError(f"All-NoData chip at {col}, {row}: {ds.name}")
    lo, hi = np.percentile(rgb[valid], [2, 98], axis=0)
    if np.any(hi <= lo):
        raise ValueError(f"No useful RGB contrast at {col}, {row}: {ds.name}")
    image = np.clip((rgb - lo) / (hi - lo), 0, 1)
    image[~valid] = 0
    stream = io.BytesIO()
    mpimg.imsave(stream, image, format="png")
    return {"url": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(),
            "col0": c, "row0": r, "size": size,
            "display_percentiles": [2, 98], "stretch_low": lo.tolist(), "stretch_high": hi.tolist(),
            "valid_fraction": float(valid.mean())}


PAGE = r'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>East image point review</title><style>
body{font:16px system-ui;max-width:1250px;margin:24px auto;padding:0 16px;color:#172331}
button,input,select,textarea{font:inherit;padding:8px;margin:4px}button{cursor:pointer}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}.chip{position:relative}
canvas{width:100%;image-rendering:pixelated;border:1px solid #889;cursor:crosshair}
textarea{width:95%;height:64px}.muted{color:#556}label{display:inline-block}
@media(max-width:700px){.pair{grid-template-columns:1fr}}
</style><h1 id="heading">East image point review</h1>
<p id="task" style="padding:16px;background:#fff3cf;border:2px solid #986000;font-weight:bold" hidden></p>
<p>Original RGB imagery: 29 July 2021 (left) and 19 July 2022 (right), 0.60 m grid.
The display stretches each chip at its 2nd/98th RGB percentiles. No prediction raster is used.</p>
<p><strong>Click the same identifiable feature in both dates.</strong> Ground points must be on stable pavement or a ground-level curb, avoiding cars, shadows, roofs and vegetation.
For an elevated point, confirm the same physical landmark is visible in both dates. A changed crown silhouette or bright patch is insufficient.
Reject ambiguous pairs and explain why. This is an exploratory, selected sample; it does not establish height accuracy or isolate an angle effect.</p>
<label>Your reviewer name <input id="reviewer" placeholder="Name / reviewer ID"></label>
<p><button id="prev">Previous</button><select id="choose"></select><button id="next">Next</button>
<button id="export">Export observations CSV</button><button id="save">Save review JSON</button></p>
<h2 id="title"></h2><p id="description"></p><p id="progress" class="muted"></p>
<div class="pair"><div><h3>2021 reference</h3><canvas id="reference"></canvas><p id="referenceCoord"></p></div>
<div><h3>2022 comparison</h3><canvas id="comparison"></canvas><p id="comparisonCoord"></p></div></div>
<p><label>Decision <select id="status"><option value="unreviewed">Unreviewed</option><option value="accepted">Accept same-feature correspondence</option><option value="rejected">Reject</option></select></label>
<button id="clear">Clear clicks</button></p>
<p id="groundCheck" hidden><label><input id="groundConfirmed" type="checkbox"> Both clicks mark the same fixed GROUND-LEVEL curb or pavement feature, not a crown, roof, vehicle or shadow.</label></p>
<label>Review notes (feature identity, ambiguity, placement uncertainty)<textarea id="notes"></textarea></label>
<p class="muted">Accepting requires two clicks, a reviewer name and notes. Decisions are kept in this page's memory; export before closing. Coordinates identify pixel centres; no subpixel measurement precision is implied by stored decimals. Files stay on your computer.</p>
<script>
const packet = __PACKET__;
const entries=packet.entries;let index=0;
const $=id=>document.getElementById(id);
if(packet.groundOnly){$('heading').textContent='Ground controls only — keep your existing crown review';$('task').hidden=false;$('task').textContent='CLICK THE CURB OR PAVEMENT, NOT A TREE. Yellow dashed boxes show approximate target areas only. Click the same precise ground landmark in both dates. Review as many clear targets as possible; at least three distinct accepted ground pairs are needed for the correction.';$('groundCheck').hidden=false;}
entries.forEach((e,i)=>{e.decision='unreviewed';e.clicks={};e.reviewNotes='';e.reviewer='';let o=document.createElement('option');o.value=i;o.textContent=e.row.point_id+' — '+e.row.object_id;$('choose').appendChild(o)});
function show(){let e=entries[index];$('choose').value=index;$('title').textContent=e.row.point_id+' · '+e.row.feature_class;$('description').textContent=e.row.notes;$('notes').value=e.reviewNotes;$('status').value=e.decision;
$('groundConfirmed').checked=!!e.groundConfirmed;
$('progress').textContent=`${index+1} / ${entries.length}; accepted ${entries.filter(x=>x.decision==='accepted').length}; rejected ${entries.filter(x=>x.decision==='rejected').length}`;
for(let side of ['reference','comparison']){let c=$(side),chip=e[side],img=new Image();c.width=chip.size;c.height=chip.size;img.onload=()=>{if(entries[index]!==e)return;let ctx=c.getContext('2d');ctx.drawImage(img,0,0);let radius=Number(e.row.target_radius_px);if(radius>0){let x=Number(e.row[side+'_col'])-chip.col0+.5,y=Number(e.row[side+'_row'])-chip.row0+.5;ctx.strokeStyle='#ffe45b';ctx.lineWidth=.6;ctx.setLineDash([2,2]);ctx.strokeRect(x-radius,y-radius,2*radius,2*radius);ctx.setLineDash([]);}let p=e.clicks[side];if(p){let x=p.col-chip.col0+.5,y=p.row-chip.row0+.5;ctx.strokeStyle='#ff3cdb';ctx.lineWidth=.7;ctx.beginPath();ctx.moveTo(x-4,y);ctx.lineTo(x+4,y);ctx.moveTo(x,y-4);ctx.lineTo(x,y+4);ctx.stroke();}$(side+'Coord').textContent=p?`column ${p.col.toFixed(2)}, row ${p.row.toFixed(2)}`:'No landmark selected';};img.src=chip.url;}}
function move(i){index=Math.max(0,Math.min(entries.length-1,i));show()}
for(let side of ['reference','comparison'])$(side).onclick=ev=>{let e=entries[index],c=$(side),r=c.getBoundingClientRect(),chip=e[side];let x=(ev.clientX-r.left-c.clientLeft)/c.clientWidth,y=(ev.clientY-r.top-c.clientTop)/c.clientHeight;if(x<0||y<0||x>=1||y>=1)return;e.clicks[side]={col:chip.col0+x*chip.size-.5,row:chip.row0+y*chip.size-.5};e.decision='unreviewed';e.groundConfirmed=false;show()};
$('prev').onclick=()=>move(index-1);$('next').onclick=()=>move(index+1);$('choose').onchange=ev=>move(Number(ev.target.value));
$('notes').oninput=ev=>entries[index].reviewNotes=ev.target.value;
$('groundConfirmed').onchange=ev=>{entries[index].groundConfirmed=ev.target.checked;if(!ev.target.checked)entries[index].decision='unreviewed';show()};
$('status').onchange=ev=>{let e=entries[index];if(ev.target.value==='accepted'&&(!e.clicks.reference||!e.clicks.comparison||!$('reviewer').value.trim()||!e.reviewNotes.trim()||(packet.groundOnly&&!e.groundConfirmed))){alert('Select the same landmark in both dates, enter your reviewer name and explain the match. For ground controls, confirm both clicks are on the ground.');ev.target.value=e.decision;return}e.decision=ev.target.value;e.reviewer=$('reviewer').value.trim();show()};
$('clear').onclick=()=>{entries[index].clicks={};entries[index].decision='unreviewed';entries[index].groundConfirmed=false;show()};
function download(name,body,type){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([body],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)}
const fields=__FIELDS__;
function quote(v){return '"'+String(v??'').replaceAll('"','""')+'"'}
$('export').onclick=()=>{let rows=entries.map(e=>({...e.row,reference_col:e.clicks.reference?.col??'',reference_row:e.clicks.reference?.row??'',comparison_col:e.clicks.comparison?.col??'',comparison_row:e.clicks.comparison?.row??'',quality_status:e.decision,reviewer:e.reviewer,notes:e.row.notes+' | Reviewer: '+e.reviewNotes+(packet.groundOnly?' | Ground-level feature confirmed: '+!!e.groundConfirmed:'')}));download(packet.exportPrefix+'observations_reviewed.csv',[fields.join(','),...rows.map(r=>fields.map(f=>quote(r[f])).join(','))].join('\n')+'\n','text/csv')};
$('save').onclick=()=>download(packet.exportPrefix+'point_review.json',JSON.stringify({inputs:packet.inputs,groundOnly:packet.groundOnly,entries:entries.map(e=>({row:e.row,decision:e.decision,clicks:e.clicks,reviewNotes:e.reviewNotes,reviewer:e.reviewer,groundConfirmed:!!e.groundConfirmed}))},null,2),'application/json');
show();
</script></html>'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/paths_and_constants.yaml")
    parser.add_argument("--reference-image", required=True, type=Path)
    parser.add_argument("--comparison-image", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--chip-size", type=int, default=96)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--ground-only", action="store_true", help="Require ground candidates and explicit ground-level confirmation")
    parser.add_argument("--export-prefix", default="", help="Filename prefix for browser downloads; e.g. ground_")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = resolve(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Review output is not empty: {out}; use a fresh directory or --overwrite")
    if not 16 <= args.chip_size <= 512:
        raise ValueError("Chip size must be between 16 and 512 pixels")
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.export_prefix):
        raise ValueError("Export prefix may contain only letters, digits, underscore and hyphen")
    config = yaml.safe_load(resolve(args.config).read_text())
    with resolve(args.candidates).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No candidate rows supplied")
    ids = [r["point_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate candidate point IDs")
    entries = []
    with rasterio.open(resolve(args.reference_image)) as ref, rasterio.open(resolve(args.comparison_image)) as cmp:
        for ds in (ref, cmp):
            if ds.crs != rasterio.crs.CRS.from_user_input(config["crs"]):
                raise ValueError(f"Imagery CRS differs from configured CRS: {ds.name}")
        for row in rows:
            if row["feature_class"] not in {"ground", "elevated"}:
                raise ValueError(f"Unsupported feature class: {row['feature_class']}")
            if args.ground_only and row["feature_class"] != "ground":
                raise ValueError("Ground-only review cannot contain elevated candidates")
            entries.append({"row": row, "reference": make_chip(ref, float(row["reference_col"]), float(row["reference_row"]), args.chip_size),
                            "comparison": make_chip(cmp, float(row["comparison_col"]), float(row["comparison_row"]), args.chip_size)})
        inputs = {"reference_image": str(Path(ref.name).resolve()), "comparison_image": str(Path(cmp.name).resolve()),
                  "candidates": str(resolve(args.candidates)), "crs": str(ref.crs),
                  "reference_transform": list(ref.transform), "comparison_transform": list(cmp.transform),
                  "reference_band_descriptions": ref.descriptions, "comparison_band_descriptions": cmp.descriptions,
                  "reference_tags": ref.tags(), "comparison_tags": cmp.tags()}
    packet = {"inputs": inputs, "entries": entries, "groundOnly": args.ground_only, "exportPrefix": args.export_prefix}
    out.mkdir(parents=True, exist_ok=True)
    # Escape '<' so an input note cannot close the JSON script element.
    html = PAGE.replace("__PACKET__", json.dumps(packet).replace("<", "\\u003c")).replace("__FIELDS__", json.dumps(FIELDS))
    (out / "review.html").write_text(html, encoding="utf-8")
    manifest = {"inputs": inputs, "candidate_count": len(entries), "accepted_observations": 0,
                "ground_only": args.ground_only, "export_prefix": args.export_prefix,
                "coordinate_convention": "zero-based pixel centres", "selection": "candidate locations supplied explicitly; no automatic acceptance",
                "display": [{"point_id": e["row"]["point_id"], **{s: {k: v for k, v in e[s].items() if k != "url"} for s in ("reference", "comparison")}} for e in entries]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logging.info("Prepared %d candidate pairs; none accepted automatically: %s", len(entries), out / "review.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
