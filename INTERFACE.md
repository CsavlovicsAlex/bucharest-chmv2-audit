# INTERFACE — data contract between the three roles

This is the **single source of truth** for every file the pipeline reads or writes:
names, formats, coordinate system, units, nodata, and who produces and consumes it.
If your script writes or reads something in `data/`, it follows this file.
To change a rule, change it here first and tell the team.

> Items marked **[PROPOSED]** were written by Role 2 and still need to be confirmed
> by the role that produces the file.

## Contents — read only what you need

| Section | Read it if you are… |
|---------|---------------------|
| [1. Global rules](#1-global-rules) | everyone |
| [2. File naming](#2-file-naming) | everyone |
| [3. Pipeline overview](#3-pipeline-overview) | everyone |
| [4. `data/raw/`](#4-dataraw) | anyone adding source data |
| [5. `data/processed/` — cutouts, cloud masks, scene metadata](#5-dataprocessed) | Role 1 (writes), Roles 2–3 (read) |
| [6. `data/processed/` — PICF-matched cutouts](#6-picf-matched-cutouts) | Role 2 (writes) |
| [7. `data/predictions/`](#7-datapredictions) | Role 2 (writes), Role 3 and demo (read) |
| [8. `data/vectors/`](#8-datavectors) (incl. [8.1 PICF roofs](#81-picf-roofs)) | Roles 1–3 (write), everyone (reads) |
| [9. `config/paths_and_constants.yaml`](#9-config) | everyone |
| [10. Role 2 scripts — how to run](#10-role-2-scripts--how-to-run) | Role 2, or anyone reproducing results |
| [11. Reading rasters correctly](#11-reading-rasters-correctly) | anyone writing analysis code |

---

## 1. Global rules

| Rule | Value |
|------|-------|
| Coordinate system | **EPSG:32635** (WGS 84 / UTM 35N, metres) for every raster and vector |
| Raster format | GeoTIFF (`.tif`), north-up, deflate-compressed |
| Vector format | GeoJSON (`.geojson`) in EPSG:32635 |
| Units | metres (heights, distances, pixel size) |
| Git | nothing under `data/` is committed except the READMEs. Commercial VHR imagery (KOMPSAT-3A, Pléiades Neo, SPOT 7) is Masterclass-licensed and must stay local |

## 2. File naming

**[PROPOSED]**

```
<sensor>_<area>_<date>_<gsd>[_<step>].tif

sensor : kompsat | pleiades | spot7 | sentinel2
area   : east | west | groz            (groz = Parcul Grozavesti)
date   : acquisition date, YYYYMMDD
gsd    : pixel size with p for the dot: 0p30m, 0p55m, 0p60m, 1p50m
step   : what was done to it (optional), e.g. cloudmask, picf, chmv2
```

Lower case, `_` between parts, no spaces, no diacritics (`grozavesti`, not `Grozăvești`).
Each step appends its suffix to the name of the file it read, so a file's history is in its name:

```
raw/         KOMPSAT-3A delivery (original names)
processed/   kompsat_east_20220719_0p60m.tif              Role 1, Script 03
processed/   kompsat_east_20220719_0p60m_cloudmask.tif    Role 1, Script 02
processed/   kompsat_east_20220719_0p60m_picf.tif         Role 2, Script 04
predictions/ kompsat_east_20220719_0p60m_picf_chmv2.tif   Role 2, Script 05
```

## 3. Pipeline overview

| Script | Owner | Reads | Writes |
|--------|-------|-------|--------|
| 01 `parse_metadata_and_overlap` | Role 1 | `raw/` tiles + `_Aux.xml` / `.DIM` | `processed/scene_metadata.csv`, `vectors/*_aoi.geojson` |
| 02 `cloud_mask_and_coregister` | Role 1 | raw tiles | co-registered tiles, `processed/*_cloudmask.tif` |
| 03 `resample_and_export_cutouts` | Role 1 | co-registered tiles, AOIs | `processed/<sensor>_<area>_<date>_<gsd>.tif` |
| 04 `picf_radiometric_match` | Role 2 | East cutouts + cloud masks, `vectors/picf_roofs.geojson` | `processed/*_picf.tif`, `processed/*_raw8.tif` |
| 05 `chmv2_sliding_inference` | Role 2 | cutouts (`*_picf.tif` for East), cloud masks | `predictions/*_chmv2.tif` |
| 06 `fetch_static_wri_chmv2` | Role 2 | AOIs or cutouts (for the grid), internet | `predictions/static_wri_chmv2_*.tif`, cache in `raw/wri_chmv2/` |
| 07 `build_stratified_controls` | Role 3 | building polygons, polygonal road surfaces, vegetation polygons and vegetation-reference coverage | source-specific building/road vectors, combined Zone 1/Zone 2/unknown controls, exclusion audit |
| 08 `score_crowns_and_controls` | Role 3 | `predictions/`, `vectors/` | statistics tables |
| 09 `generate_paper_figures` | Role 3 | tables, predictions | `figures/` |

## 4. `data/raw/`

- Original Masterclass tiles with their `_Aux.xml` / `.DIM` metadata, **as delivered**. Never modified; scripts write to `processed/`.
- `wri_chmv2/` — download cache of the Meta/WRI CHMv2 map, filled by Script 06: `<quadkey>.tif` (uint8 metres, EPSG:3857) and `<quadkey>.geojson` (source-image footprints with `acq_date`).

## 5. `data/processed/`

**[PROPOSED]** — Role 1 please confirm or correct.

### 5.1 Image cutouts — `<sensor>_<area>_<date>_<gsd>.tif` (Role 1, Script 03)

| Property | Value |
|----------|-------|
| CRS | EPSG:32635 |
| Bands | **1 = Red, 2 = Green, 3 = Blue, 4 = NIR** (NIR only if the sensor has it; Role 3 needs it for NDVI). Reorder from the delivery order (often B,G,R,NIR) here, so nobody else has to |
| Data type | the sensor's original type (usually `uint16`), no stretch applied |
| Nodata | `0` in all bands, declared as the GeoTIFF nodata value |
| Resampled (`0p60m`) | bicubic; grid edges on multiples of 0.60 m |
| East pair (14.2° and 24.5°) | **identical grid**: same transform, width and height for 2021 and 2022, so pixel (r, c) is the same ground in both |
| Native | the sensor's own pixel size, not resampled |

| Area | Sensor | Native | Resampled |
|------|--------|--------|-----------|
| East overlap | KOMPSAT-3A 2021-07-29 (14.2°) | `kompsat_east_20210729_0p55m.tif` | `kompsat_east_20210729_0p60m.tif` |
| East overlap | KOMPSAT-3A 2022-07-19 (24.5°) | `kompsat_east_20220719_0p55m.tif` | `kompsat_east_20220719_0p60m.tif` |
| Grozăvești | Pléiades Neo | `pleiades_groz_<date>_0p30m.tif` | `pleiades_groz_<date>_0p60m.tif` |
| Grozăvești | KOMPSAT-3A | `kompsat_groz_<date>_0p55m.tif` | `kompsat_groz_<date>_0p60m.tif` |
| Grozăvești | SPOT 7 | `spot7_groz_<date>_1p50m.tif` | `spot7_groz_<date>_0p60m.tif` |

### 5.2 Cloud / shadow masks — `<cutout name>_cloudmask.tif` (Role 1, Script 02)

| Property | Value |
|----------|-------|
| Grid | exactly the same as the cutout it belongs to |
| Data type | `uint8`, 1 band |
| Values | **`1` = cloud or cloud shadow (exclude)**, `0` = clear |

### 5.3 Scene metadata — `scene_metadata.csv` (Role 1, Script 01)

One row per scene, columns:
`scene_id, sensor, date, time_utc, off_nadir_deg, sat_azimuth_deg, sun_elevation_deg, sun_azimuth_deg, native_gsd_m, cloud_grade, source_file`.
`scene_id` is the file-name prefix, e.g. `kompsat_east_20220719`.

## 6. PICF-matched cutouts

`<cutout name>_picf.tif` and `<cutout name>_raw8.tif` in `data/processed/` (Role 2, Script 04).

| Property | Value |
|----------|-------|
| Grid | same as the input cutout |
| Bands | 1 = R, 2 = G, 3 = B |
| Data type | `uint8` (0–255). The **same** stretch for both East scenes, after matching the 2022 scene to the 2021 scene on the PICF roofs |
| Nodata | `0` |
| `_raw8.tif` | same stretch, no matching — kept for the ablation |

How the matching uses the PICF roofs ([§8.1](#81-picf-roofs)): for each band, the pixels inside the roof
polygons (minus cloud-masked pixels) give the mean and standard deviation in both scenes; the 2022
scene gets a per-band gain and offset so its roof statistics equal the 2021 ones. The gains, offsets
and number of roof pixels used are stored as tags in the `_picf.tif` files.

## 7. `data/predictions/`

Canopy-height rasters from Role 2 (Scripts 05–06), read by Role 3 (Scripts 08–09) and the demo.

### 7.1 Format of every file in this folder

| Property | Value |
|----------|-------|
| Format | GeoTIFF, 1 band, deflate-compressed |
| CRS | EPSG:32635 |
| Data type | `float32` |
| Units | **metres** of canopy height above ground |
| Nodata | **`-9999`** (no image, clouds, outside the area) |
| Band description | `canopy_height_m` |
| Metadata tags | how the file was made (source, model, settings, height summary): `gdalinfo <file>` or `src.tags()` |

### 7.2 Our CHMv2 predictions — `<input name>_chmv2.tif` (Script 05)

- One file per input cutout; name = input name + `_chmv2`.
- **Same grid as the input cutout** (same transform, width, height): pixel (r, c) of the prediction is pixel (r, c) of the image.
- Model `facebook/dinov3-vitl16-chmv2-dpt-head`, zero-shot; 512 × 512 px chips, 50 % overlap, Hann blending, float16.
- Tags: `source_file`, `model`, `chip_size_px`, `chip_overlap`, `blend_window`, `bands_rgb`, `stretch`, `input_gsd_m`, `summary`.

### 7.3 Meta/WRI published map — `static_wri_chmv2_<area>.tif` (Script 06)

- Meta's global CHMv2 map (AWS Open Data, CC BY 4.0) clipped and reprojected to EPSG:32635 at its own ground resolution (~0.85 m in Bucharest).
- For viewing and the demo. **Not** on our cutout grids.

### 7.4 Meta/WRI map on our grid — `static_wri_chmv2_on_<cutout name>.tif` (Script 06 `--match-grid`)

- The same map resampled (bilinear) onto exactly the grid of one cutout. **Use this one for pixel-by-pixel or crown-level comparisons.**

### 7.5 Caveats of the Meta/WRI map

- Made from **different satellite images** than ours (other dates and viewing angles); the date range is in the `acq_date_range` tag.
- The original stores whole metres; after resampling values have decimals.
- Pixels outside Meta's source images are nodata (the original stores 0 there).
- Cite as in the `citation` tag.

## 8. `data/vectors/`

**[PROPOSED]** — Roles 1 and 3 please confirm or correct. The Role 3 export rows below document the current Script 07 contract. Vector outputs use GeoJSON in EPSG:32635.

| File | Producer | Content | Required attributes |
|------|----------|---------|---------------------|
| `east_overlap_aoi.geojson` | Role 1 | 1 polygon: overlap of the 2021 and 2022 East tiles | — |
| `grozavesti_park_aoi.geojson` | Role 1 | 1 polygon: Parcul Grozăvești study area | — |
| `<source>_buildings_east.geojson` | Role 3 | polygonal building footprints for one validated source label; e.g. OSM → `osm_buildings_east.geojson`, GBA → `gba_buildings_east.geojson`; repeated files with the same label may be combined | `source` (actual source label), `source_labels`, `source_id`, `type=building`, `zone`, `distance_m`, `coverage_status`; source attributes retained |
| `<source>_roads_east.geojson` | Role 3 | polygonal road-surface geometries for one validated source label; e.g. OSM → `osm_roads_east.geojson` | `source` (actual source label), `source_labels`, `source_id`, `type=road`, `zone`, `distance_m`, `coverage_status`; `highway` and other source attributes retained when present |
| `zone1_pure_builtup.geojson` | Role 3 | combined eligible building/road surfaces strictly more than 15 m from mapped vegetation | `source` (actual label, or `multiple` for a deduplicated cross-source geometry), `source_labels`, available `source_id`, `type` (`building` / `road`), `zone`, `distance_m`, `coverage_status` |
| `zone2_canopy_spillover.geojson` | Role 3 | combined eligible building/road surfaces from 0 through 15 m from mapped vegetation, inclusive | `source` (actual label, or `multiple` for a deduplicated cross-source geometry), `source_labels`, available `source_id`, `type` (`building` / `road`), `zone`, `distance_m`, `coverage_status` |
| `unknown_controls.geojson` | Role 3 | building/road surfaces without sufficient vegetation-reference coverage for Zone 1/Zone 2 assignment | same provenance and status properties as the combined zones; `distance_m` may be null |
| `unknown_and_excluded_controls.csv` | Role 3 | audit of unknown and excluded source features | `source_id`, `source_type`, `zone`, `distance_m`, `coverage_status`, `reason` |
| `grozavesti_crowns.geojson` | Role 3 | the 661 delineated tree crowns | `crown_id` (unique integer) |
| `picf_roofs.geojson` | Roles 1 + 2 together (plan, Week 2) | 20–30 (target 25) PICF roofs in the East overlap, see §8.1 | `roof_id` (unique integer), `material` (`concrete` / `asphalt` / `other`) |

The two AOI paths are in the config and read automatically by Script 06.

Script 07 requires a source label in `SOURCE=PATH` for each building or road input. Labels are lowercase filename-safe slugs of at most 48 characters, starting with a letter and containing only letters, digits, `_` or `-`. Exports are named `<source>_buildings_east.geojson` or `<source>_roads_east.geojson`. Different providers are never combined into a file named for only one provider. Exact duplicate surfaces are retained once in combined strata with `source=multiple`, comma-delimited `source_labels`, and `duplicate_source_provenance` containing source IDs and attributes. A source-specific export retains the matching source label and source feature records. If an ID field is supplied, its original value remains in the source properties and the derived `source_id` is source-qualified; without one, Script 07 uses the input row position. Its additional geometry diagnostics are `geometry_repair` and `excluded_components`; a `duplicate_source_provenance` JSON array is written when deduplication combines source records.

Road inputs must be actual polygonal road surfaces. Script 07 does not buffer road centrelines. Centreline buffering requires an explicitly agreed road-width rule; until a width or polygonal surface source is agreed, road-surface classification is unavailable. The `highway` attribute is preserved when present, as are other source properties.

Distance is measured in metres in EPSG:32635. Zone 1 is strictly `distance_m > 15`; Zone 2 is `0 <= distance_m <= 15`. Classification remains `zone=unknown` when the vegetation reference is not asserted complete, a vegetation distance cannot be computed, or the coverage polygon does not cover the feature and its 15 m neighborhood. `coverage_status` records the run-level completeness assertion: the CLI writes `unverified` unless `--coverage-complete` is explicitly supplied and the vegetation layer contains usable polygons; then it writes `verified_present`. An empty vegetation layer stays `unverified`, and a feature may still have `zone=unknown` with `coverage_status=verified_present` when its local coverage polygon is insufficient. Script 08 excludes UNKNOWN/unsupported zones from control summaries. The flag records an operator assertion and does not prove complete vegetation mapping or physically vegetation-free controls.

### 8.1 PICF roofs

**PICF = Pseudo-Invariant Calibration Feature**: a surface whose real appearance did not change
between the 2021 and 2022 East scenes. Any colour difference measured on it comes from imaging
conditions (haze, atmosphere, processing), so Script 04 uses these roofs to correct the 2022 scene
before CHMv2 inference. Without this, RQ1 height differences could partly come from colour, not
from viewing angle.

Selection criteria for each roof polygon:

| Criterion | Why |
|-----------|-----|
| Flat roof, concrete or asphalt / bitumen | looks the same from 14.2° and 24.5°; no tilt or self-shadow |
| Large: at least ~20 × 20 m | many clean pixels (≥ ~1,000 at 0.60 m) |
| Low building, ideally ≤ ~10 m (1–3 storeys) | roofs are shifted by Δd = h · tan(θ) between the scenes (ground-only co-registration); a 10 m roof moves ~2 m more at 24.5° than at 14.2°, a 30 m roof ~6 m |
| Polygon drawn ≥ 3 m inside the roof edges | the polygon stays on the roof in both scenes despite that shift |
| Uniform surface: no solar panels, rooftop gardens, HVAC clusters, parked cars, construction | nothing that could change between 2021 and 2022 |
| Not cloud / cloud shadow in either scene (check the 2022 cloud mask) | haze must not bias the reference |
| Not shaded by taller buildings or trees in either scene | shadows differ between the dates |
| Spread across the whole East overlap, with a mix of bright and dark roofs | the correction should hold everywhere and over the full brightness range |

Draw the polygons in QGIS on the 2021 `0p60m` cutout, check each one on the 2022 cutout, and
save as `data/vectors/picf_roofs.geojson` (EPSG:32635).

## 9. Config

`config/paths_and_constants.yaml` — every script reads shared values from here instead of hard-coding them.

| Key | Meaning |
|-----|---------|
| `crs` | `EPSG:32635` |
| `paths.*` | `raw`, `processed`, `predictions`, `vectors`, `figures` (relative to the repo root) |
| `aoi.east_overlap`, `aoi.grozavesti_park` | AOI GeoJSON paths (Section 8) |
| `model.*` | `hf_id`, `dtype`, `target_gsd_m` (0.60), `chip_size_px` (512), `chip_overlap` (0.5), `blend_window` (hann) |
| `controls.*` | `vegetation_buffer_m` (15), `fpr_thresholds_m` ([1.0, 2.0]) |
| `scenes.*` | date, off-nadir angle, sun elevation (and cloud grade) of the East pair |

## 10. Role 2 scripts — how to run

Setup (from the repo root):

```bash
pip install -r requirements.txt pytest
huggingface-cli login        # only for Script 05 with the real model; accept the gated licence first
```

Script 05 with the real model needs an NVIDIA GPU (fp16, ~4–6 GB VRAM) or Colab; everything else runs anywhere.

### 10.0 Script 04 — PICF radiometric matching

```bash
# defaults: 2021 = reference, 2022 = target (processed/), roofs from vectors/picf_roofs.geojson
python src/role2_modeling/04_picf_radiometric_match.py

# explicit files, histogram matching instead of mean/std
python src/role2_modeling/04_picf_radiometric_match.py --method histogram \
    --reference data/processed/kompsat_east_20210729_0p60m.tif \
    --target    data/processed/kompsat_east_20220719_0p60m.tif \
    --roofs     data/vectors/picf_roofs.geojson

# then CHMv2 on the matched pair (already uint8, so Script 05 applies no further stretch)
python src/role2_modeling/05_chmv2_sliding_inference.py --exclude-mask data/processed/kompsat_east_20220719_0p60m_cloudmask.tif data/processed/kompsat_east_20220719_0p60m_picf.tif
```

Writes `<cutout>_picf.tif` and `<cutout>_raw8.tif` for both scenes ([§6](#6-picf-matched-cutouts)). Cloud masks
`<cutout>_cloudmask.tif` next to the inputs are used automatically if they exist.

| Option | Use |
|--------|-----|
| `--bands R G B` | 1-based band numbers of R,G,B (default `1 2 3`) |
| `--method` | `moment` (default: per-band gain/offset from roof mean/std) or `histogram` (quantile mapping) |
| `--hist-range LO HI`, `--hist-step` | percentiles of the quantile map (default 1–99, step 1) |
| `--min-roof-px` | skip roofs with fewer usable pixels (default 200) |
| `--min-roofs` | fail if fewer roofs remain (default 10) |
| `--percentiles LO HI` | shared stretch, from the reference scene (default 2 98) |
| `--reference-mask`, `--target-mask`, `--no-cloudmask` | other cloud masks, or none |

Quality is logged and stored as tags (`picf_quality`, `picf_loo`): roof mean/std and RMSE before/after, and the
**leave-one-roof-out** error (fit without one roof, mean |roof-mean difference| on it, averaged over roofs; in DN
and in uint8 levels). Report `picf_loo` → `mae_roof_mean_after` in the paper.

### 10.1 Script 05 — CHMv2 inference

```bash
# pipeline check without the model (a normal photo also works with --allow-any-crs --keep-zeros)
python src/role2_modeling/05_chmv2_sliding_inference.py --dummy data/processed/<cutout>.tif

# real model on a small window first (col row width height)
python src/role2_modeling/05_chmv2_sliding_inference.py --window 0 0 1024 1024 data/processed/<cutout>.tif

# full run with the cloud mask
python src/role2_modeling/05_chmv2_sliding_inference.py --exclude-mask data/processed/<cutout>_cloudmask.tif data/processed/<cutout>.tif
```

| Option | Use |
|--------|-----|
| `--bands R G B` | 1-based band numbers if the file is not R,G,B |
| `--window C R W H` | process only part of the image |
| `--exclude-mask` | raster on the same grid, non-zero = skip (clouds) |
| `--stretch` | `auto` (8-bit untouched, else 2–98 % percentile), `none`, `percentile`, `fixed --stretch-range LO HI` |
| `--batch-size` | chips per GPU batch (default 4) |
| `--dummy` | brightness "model", no GPU / login needed; output `_dummy.tif` |

### 10.2 Script 06 — Meta/WRI static map

```bash
python src/role2_modeling/06_fetch_static_wri_chmv2.py                                           # config AOIs, else Bucharest box
python src/role2_modeling/06_fetch_static_wri_chmv2.py --bbox 26.05 44.44 26.07 44.45 --name grozavesti
python src/role2_modeling/06_fetch_static_wri_chmv2.py --match-grid data/processed/<cutout>.tif --no-native
```

Tiles (20–250 MB each) download once to `data/raw/wri_chmv2/`; `--offline` uses only those.

### 10.3 Tests

```bash
pytest src/role2_modeling/tests -v                       # offline, no GPU
CHMV2_SMOKE=1 pytest src/role2_modeling/tests -k smoke   # real CHMv2 model (Windows cmd: set CHMV2_SMOKE=1 first)
```

### 10.4 Checking real outputs

- Open in QGIS over the RGB cutout or an OpenStreetMap basemap.
- Park trees roughly 5–30 m; roads, plazas, flat roofs close to 0 m.
- No grid lines every 256 px; heights line up with the trees in the image.
- Our CHMv2 output and the Meta/WRI map should look broadly similar over the same trees.

## 11. Reading rasters correctly

```python
import rasterio

with rasterio.open("data/predictions/<file>.tif") as src:
    h = src.read(1, masked=True)      # nodata (-9999) is masked, not treated as a height
    print(src.crs, src.res, src.tags())
```

- Never compute statistics on the raw array without masking: −9999 would wreck means and percentiles.
- Two rasters can be compared pixel by pixel only if `src.transform`, `src.width` and `src.height` are identical. Otherwise use a `static_wri_chmv2_on_*` file or resample first.
- Vectors: `geopandas.read_file(path)`; check `gdf.crs == "EPSG:32635"` before overlaying on rasters.
