# swipe_demo/

Split-screen swipe map comparing CHMv2 predictions for the East KOMPSAT-3A pair:
**29 Jul 2021 (14.2° off-nadir)** vs. **19 Jul 2022 (24.5° off-nadir)**. It's the deliverable for the 2-minute demo video.

`build_swipe_demo.py` warps both predictions onto one shared Web-Mercator grid and stores heights at 0.25 m steps.
It writes **one self-contained HTML file**: Leaflet is inlined and the data is embedded.
Double-click the file to open it; no server is needed. Only the background basemap needs internet.

> The page contains derived predictions (and VHR imagery if you add `--rgb-*`), so it is written to `data/demo/`, which git ignores.
> Don't commit or publish it: the Masterclass licence applies.

## Build

From the repo root, after `pip install -r requirements.txt` (needs rasterio, numpy, pyyaml and Pillow; Pillow comes with matplotlib):

```bash
# 1. pipeline check, no real data needed (watermarked "SYNTHETIC")
python src/role2_modeling/swipe_demo/build_swipe_demo.py --synthetic

# 2. real data, defaults = PICF predictions from INTERFACE.md §7.2, whole common extent
python src/role2_modeling/swipe_demo/build_swipe_demo.py

# 3. the video version: zone outlines + paper stats, same-date imagery under the heights, PICF/RAW8 toggle
python src/role2_modeling/swipe_demo/build_swipe_demo.py \
    --zones      data/vectors/east_trees_aoi.geojson \
    --rgb-left   data/processed/kompsat_east_20210729_0p60m_picf.tif \
    --rgb-right  data/processed/kompsat_east_20220719_0p60m_picf.tif \
    --right-raw8 data/predictions/req1/kompsat_east_20220719_0p60m_raw8_chmv2.tif \
    --crop-zone E05 --pad 400 --max-px 3000
open data/demo/swipe_demo.html
```

Windows (PowerShell, from the repo root):

```powershell
python src\role2_modeling\swipe_demo\build_swipe_demo.py `
    --zones      data\vectors\east_trees_aoi.geojson `
    --rgb-left   data\processed\kompsat_east_20210729_0p60m_picf.tif `
    --rgb-right  data\processed\kompsat_east_20220719_0p60m_picf.tif `
    --right-raw8 data\predictions\req1\kompsat_east_20220719_0p60m_raw8_chmv2.tif `
    --crop-zone ALL --pad 150 --max-px 3600
start data\demo\swipe_demo.html
```

| Option | Use |
|--------|-----|
| `--left`, `--right` | the 2021 / 2022 predictions (default: `kompsat_east_2021…/2022…_0p60m_picf_chmv2.tif`) |
| `--right-raw8` | adds a PICF ↔ RAW8 toggle for the 2022 side (the radiometric ablation) |
| `--rgb-left`, `--rgb-right` | same-date imagery under each side; also enables the "Imagery only" view |
| `--zones` | GeoJSON of E01–E07, e.g. `data/vectors/east_trees_aoi.geojson` (property `area_id`; EPSG:32635 or 4326) → outlines, fly-to buttons and Table II stats |
| `--crop-zone E05 --pad 400` / `--bbox W S E N` | crop the area; `--crop-zone ALL` = box around all zones (the full 43 km² overlap gets coarse at `--max-px`) |
| `--max-px` | longest side of the embedded grid (default 2400). Higher means sharper and a bigger file: 3000 px ≈ 15–25 MB |
| `--out` | output path (default `data/demo/swipe_demo.html`) |

Pixels above 63.5 m are clipped for display only; the script prints a note if this happens.

## Using the page

| Key / control | Action |
|---------------|--------|
| drag the white handle | swipe between 2021 (left) and 2022 (right) |
| **Space** / ▶ Sweep | automatic left-right sweep (~6 s), for recording |
| **D** | difference map, 2022 − 2021 (blue = 2022 lower, red = 2022 higher, ±6 m) |
| **I** | imagery only: swipe the RGB to see crowns lean/shift between the passes |
| **P** | 2022 PICF ↔ RAW8 |
| **1–7**, **0** | fly to zone E01…E07 with its stats card; back to overview |
| **H** | hide the control panel (clean frame for recording) |
| hover | readout: 2021 height · 2022 height · Δ at the cursor |
| sliders | hide heights below X m (default 1 m, so roads/roofs show the basemap), colour max, opacity |

Zone stats are hard-coded from paper Table II (2022 minus 2021, common-valid support). They are not recomputed in the browser.

## 2-minute demo video: suggested shot list

Record the browser window full-screen (Windows: Win+Alt+R with Xbox Game Bar, or OBS) at 1920×1080. Press **H** first.

| Time | On screen | Say (roughly) |
|------|-----------|---------------|
| 0:00–0:15 | overview, divider in the middle | "Same East Bucharest trees, two KOMPSAT-3A passes a year apart: 14.2° on the left, 24.5° off-nadir on the right, both run through CHMv2 zero-shot." |
| 0:15–0:35 | **Space** (sweep) | "Swiping shows the same canopy predicted differently between passes." |
| 0:35–0:55 | **5** (E05), hover over 2–3 crowns | "In E05 the 2022 pass predicts on average about 4.1 m more; the readout shows the per-pixel difference." |
| 0:55–1:15 | **I**, sweep the imagery | "In the raw images the crowns lean differently: oblique viewing moves elevated objects even when the ground is co-registered." |
| 1:15–1:35 | **I** off, **D** (difference) | "The difference map shows red/blue pairs around crowns: a pattern shift plus a vertical change. Our correlation gates could not confirm a displacement." |
| 1:35–1:50 | **P** (RAW8 ↔ PICF) | "Radiometric matching shifts the mean but does not remove the repeat-pass difference." |
| 1:50–2:00 | **0** (overview), caption visible | "These are prediction differences, not measured growth. Date, geometry and radiometry are confounded, so a deployment should compare outputs under matched conditions." |

## Files

- `build_swipe_demo.py`: the builder (plus `--synthetic` test data generator)
- `template.html`: page template (Leaflet swipe, canvas colouring, hover probe, zone tour)
- `vendor/leaflet.js`, `vendor/leaflet.css`: Leaflet 1.9.4, BSD-2 (`vendor/LEAFLET_LICENSE`)
