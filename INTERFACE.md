# INTERFACE — data contract between the three roles

This is the **single source of truth** for every file the pipeline reads or writes:
names, formats, coordinate system, units, nodata, and who produces and consumes it.
If your script writes or reads something in `data/`, it follows this file.
To change a rule, change it here first and tell the team.

> **Research-question numbering.** This file uses the paper's numbering: **RQ1** = input resolution
> (Grozăvești crowns), **RQ2** = viewing geometry / repeat pass (East KOMPSAT-3A pair), **RQ3** = built-surface
> controls. Some script, folder and output names keep the earlier numbering, in which resolution was RQ2 and
> off-nadir geometry was RQ1: `12_audit_rq2_delivery.py`, `13_analyze_rq1_offnadir_predictions.py` and its
> `rq1_*` outputs, `data/predictions/req1/` (East pair) and `data/predictions/req2/` (resolution products).
> These names are kept so existing commands and outputs still work.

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
| [9. `config/paths_and_constants.yaml`](#9-config) (incl. [9.1 Role 1 scripts](#91-role-1-scripts--how-to-run)) | everyone |
| [10. Role 2 scripts — how to run](#10-role-2-scripts--how-to-run) (incl. the swipe demo) | Role 2, or anyone reproducing results |
| [11. Reading rasters correctly](#11-reading-rasters-correctly) | anyone writing analysis code |
| [Role 3 architecture and scope](#role-3-architecture-and-scope) and the sections after it | Role 3, or anyone reproducing the paper's tables |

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

```
<sensor>_<area>_<date>_<gsd>[_<step>].tif

sensor : kompsat | pleiades | spot7 | sentinel2
area   : east | west | groz | carol    (groz = Parcul Grozavesti, carol = Parcul Carol I 3-sensor overlap)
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
| 01 `parse_metadata_and_overlap` | Role 1 | `raw/` tiles + `_Aux.xml` / `.DIM` + `06_Vector_Data` | `processed/scene_metadata.csv`, `processed/scene_parallax_summary.json`, `vectors/*_aoi.geojson` |
| 02 `cloud_mask_and_coregister` | Role 1 | raw East tiles, `east_overlap_aoi.geojson` | `processed/coregistration_east.json`, raw East cloud mask |
| 03 `resample_and_export_cutouts` | Role 1 | raw tiles, `coregistration_east.json`, AOIs | `processed/<sensor>_<area>_<date>_<gsd>.tif` + `*_cloudmask.tif`, `processed/registration_validation_east.json` |
| 03b `suggest_picf_roofs` | Roles 1 + 2 | East `0p60m` cutouts + cloud mask, OSM footprints | `vectors/picf_roofs.geojson`, `processed/picf_roofs_contact_sheet.png`, `processed/picf_roofs_summary.json` |
| 04 `picf_radiometric_match` | Role 2 | East cutouts + cloud masks, `vectors/picf_roofs.geojson` | `processed/*_picf.tif`, `processed/*_raw8.tif` |
| 05 `chmv2_sliding_inference` | Role 2 | cutouts (`*_picf.tif` for East), cloud masks | `predictions/*_chmv2.tif` |
| 06 `fetch_static_wri_chmv2` | Role 2 | AOIs or cutouts (for the grid), internet | `predictions/static_wri_chmv2_*.tif`, cache in `raw/wri_chmv2/` |
| 07 `07_build_stratified_controls.py` | Role 3 | building polygons, optional road-surface polygons, vegetation polygons and optional coverage polygons | source-specific exports, Zone 1/Zone 2/unknown GeoJSON, exclusion CSV and geometry diagnostics |
| 08 `08_score_crowns_and_controls.py` | Role 3 | prediction GeoTIFFs, optional crown polygons and/or control polygons, optional aligned cloud mask | per-feature, paired-crown, control-zone and provenance CSV/JSON |
| 09 `09_generate_paper_figures.py` | Role 3 | Script 08 tables | descriptive crown/control PNGs, figure index and methods note |
| 10a `10_audit_offnadir_effects.py` | Role 3 | Role 1 scene metadata and registration/coregistration JSON | theoretical relief and independent ground-registration audit JSON/figures |
| 10b `10_measure_offnadir_displacement.py` | Role 3 | two imagery rasters, reviewed paired observations and per-image metadata JSON | displacement tables, summaries, vectors, provenance and supported figures |
| 11 `11_analyze_resolution_sensitivity.py` | Role 3 | same-acquisition native/coarse imagery, crown polygons and optional raw source/predictions | resolution preflight JSON, crown support and optional prediction-validation/paired CSVs |
| 12 `12_audit_rq2_delivery.py` | Role 3 | extracted Role 2 prediction delivery, corresponding imagery and crown polygons | validation JSON, summary/edge-profile tables, paired crown tables and figures |
| 13 `13_analyze_rq1_offnadir_predictions.py` | Role 3 | four East predictions, E01–E07 areas, optional mask/metadata/cloud mask | prediction, coverage, vertical, ablation and horizontal diagnostics |
| 14 `14_analyze_rq3_negative_controls.py` | Role 3 | NDVI-stratified building (or road) controls from `prepare_rq3_vegetation.py`, the four East predictions, cloud mask | unique-pixel exceedance tables per NDVI threshold, paired-date changes, provenance, summary |
| RQ3 helpers | Role 3 | OSM, East imagery, controls, predictions | OSM candidates, NDVI strata, visual-review samples, road patches ([RQ3 and publication scripts](#rq3-and-publication-scripts)) |
| `publication/` | Role 3 | saved outputs of Scripts 11–14, reviewed points, vectors | paper tables, robustness reruns, Figs. 1–3 ([RQ3 and publication scripts](#rq3-and-publication-scripts)) |
| `swipe_demo/build_swipe_demo.py` | Role 2 | the East 2021/2022 predictions (+ optional RAW8, imagery, E01–E07 zones) | one self-contained `data/demo/swipe_demo.html` (git-ignored, [§10.5](#105-swipe-demo)) |
| benchmark `benchmark_control_distances.py` | Role 3 | deterministic synthetic geometries | synthetic distance benchmark JSON |

## 4. `data/raw/`

- Original Masterclass tiles with their `_Aux.xml` / `.DIM` metadata, **as delivered**. Never modified; scripts write to `processed/`.
- `wri_chmv2/` — download cache of the Meta/WRI CHMv2 map, filled by Script 06: `<quadkey>.tif` (uint8 metres, EPSG:3857) and `<quadkey>.geojson` (source-image footprints with `acq_date`).

## 5. `data/processed/`

Confirmed by Role 1 against `01_DATA_GUIDE.pdf`.

### 5.1 Image cutouts — `<sensor>_<area>_<date>_<gsd>.tif` (Role 1, Script 03)

| Property | Value |
|----------|-------|
| CRS | EPSG:32635 |
| Bands | **1 = Red, 2 = Green, 3 = Blue, 4 = NIR**. Stacked from KOMPSAT-3A pan-sharpened `_PR/_PG/_PB/_PN.tif`, Pléiades Neo `_RGB_` + `_NED_` band 1, or SPOT 7 bands 1–4 |
| Data type | the sensor's original type (`uint16` 14-bit DN for KOMPSAT-3A; `uint8` display/ortho DN for Pléiades Neo and SPOT 7), no stretch applied |
| Nodata | `0` in all bands, declared as the GeoTIFF nodata value. Valid in-footprint pixels with raw `DN == 0` are clamped to `1` so `np.all(bands != 0, axis=0)` never drops dark valid shadow pixels |
| Resampled (`0p60m`) | bicubic (`Resampling.cubic`), single-pass warp from raw sensor grid; grid edges on multiples of 0.60 m |
| East pair (14.2° and 24.5°) | **identical grid**: same transform, width and height for 2021 and 2022, with Script 02's ground-only sub-pixel shift composed directly into the 2022 warp |
| Native | the sensor's own pixel size (`0.30 m`, `0.55 m`, `1.50 m`), snapped to metric multiples in EPSG:32635 |

| Area | Sensor | Native | Resampled |
|------|--------|--------|-----------|
| East overlap | KOMPSAT-3A 2021-07-29 (14.2°) | `kompsat_east_20210729_0p55m.tif` | `kompsat_east_20210729_0p60m.tif` |
| East overlap | KOMPSAT-3A 2022-07-19 (24.5°) | `kompsat_east_20220719_0p55m.tif` | `kompsat_east_20220719_0p60m.tif` |
| Grozăvești (661 crowns) | Pléiades Neo 2023-08-02 | `pleiades_groz_20230802_0p30m.tif` | `pleiades_groz_20230802_0p60m.tif` |
| Grozăvești (661 crowns) | SPOT 7 2021-08-20 | `spot7_groz_20210820_1p50m.tif` | `spot7_groz_20210820_0p60m.tif` |
| Grozăvești (661 crowns) | KOMPSAT-3A | *not available — see §5.4* | *not available — see §5.4* |
| Carol I (3-sensor overlap) | Pléiades Neo 2023-08-02 | `pleiades_carol_20230802_0p30m.tif` | `pleiades_carol_20230802_0p60m.tif` |
| Carol I (3-sensor overlap) | KOMPSAT-3A 2021-08-25 | `kompsat_carol_20210825_0p55m.tif` | `kompsat_carol_20210825_0p60m.tif` |
| Carol I (3-sensor overlap) | SPOT 7 2021-08-20 | `spot7_carol_20210820_1p50m.tif` | `spot7_carol_20210820_0p60m.tif` |

### 5.2 Cloud / shadow masks — `<cutout name>_cloudmask.tif` (Role 1, Scripts 02–03)

| Property | Value |
|----------|-------|
| Grid | **identical** to the cutout it belongs to (detected in Script 02 on the ground-aligned `2021` reference frame and warped onto both `0p55m` and `0p60m` cutout grids in Script 03 without double-shifting; tagged `coordinate_frame="aligned_to_reference_2021"`) |
| Data type | `uint8`, 1 band |
| Values | **`1` = cloud or cloud shadow (exclude)**, `0` = clear |

### 5.3 Scene metadata & registration diagnostics (Role 1, Scripts 01–02)

- `scene_metadata.csv` — one row per scene, columns:
  `scene_id, sensor, date, time_utc, off_nadir_deg, incidence_deg, sat_azimuth_deg, sun_elevation_deg, sun_azimuth_deg, native_gsd_m, cloud_grade, source_file`.
  `scene_id` is the file-name prefix, e.g. `kompsat_east_20220719`. `off_nadir_deg` holds the spacecraft off-nadir angle (`Angle/OffNadir` in KOMPSAT, `VIEWING_ANGLE` in DIMAP v2; left blank if omitted), whereas `incidence_deg` holds the ground target incidence / view zenith angle (`Angle/Incidence` in KOMPSAT, `INCIDENCE_ANGLE` in DIMAP, or spherical-Earth fallback from `off_nadir_deg` if missing).
- `scene_parallax_summary.json` — per-scene `tan_theta` (`tan(incidence_deg)`), expected 20 m tree displacement (`Δd = h · tan(θ_inc)`), and 2D differential parallax vector between the 2021 and 2022 East passes.
- `coregistration_east.json` — sub-pixel ground-plane shift `(dx_m, dy_m)` applying `2022 -> 2021`, tie-point count, `initial_offset_m`, `inlier_scatter_m`, leave-one-out `holdout_rmse_m`, 2D `affine_trend` slopes, `raw_cloudmask_coordinate_frame` (`"aligned_to_reference_2021"`), and post-export `independent_check` summary.
- `registration_validation_east.json` & `registration_residuals_east.png` — independent registration accuracy check measured by Script 03 on `256 × 256` flat-ground patches of the exported `0p60m` East cutouts that do not overlap any Script 02 fit window, plus residual-vs-Easting/Northing trend plots.

### 5.4 Dataset audit finding (Roles 2 & 3 please read!) — KOMPSAT-3A over Parcul Grozăvești

Pixel-level verification by Role 1 discovered an inaccuracy in the Masterclass `01_DATA_GUIDE.pdf` (Figure 1 & §10.2): **none of the 8 KOMPSAT-3A tiles in the Masterclass package contain valid (`DN > 0`) pixels over Parcul Grozăvești** (`E = 424,706–425,249 m, N = 4,920,553–4,921,232 m` in `EPSG:32635`).

- Although both `K3A_20190707...00026799_L1G` and `K3A_20210825...00069107_L1G` have outer North-up GeoTIFF bounding boxes that enclose the park, KOMPSAT-3A's `97.5°` sun-synchronous scan strip is rotated ~`11°` inside each file:
  - In `2019-07-07` (`00026799`), valid pixels at the park's latitude start at `E = 425,408 m` (`160 m` east of the park), placing Parcul Grozăvești inside the `0`-filled bottom-left corner triangle.
  - In `2021-08-25` (`00069107`), valid pixels at the park's longitude start at `N = 4,919,100 m` (`1.4 km` south of the park), placing Parcul Grozăvești inside the `0`-filled top-left corner triangle.
- **How the resolution comparison (RQ1) is run**:
  1. **Individual Crown Level (`groz` — 661 Parcul Grozăvești crowns)**: Run & score **Pléiades Neo (`0.30 m` vs. `0.60 m`)**, **SPOT 7 (`1.50 m` vs. `0.60 m`)**, and **Static Meta/WRI CHMv2 (`~0.85 m`)** across `grozavesti_crowns.geojson` (already exported in `EPSG:32635` by Script 01).
  2. **True 3-Sensor Same-Park Overlap (`carol` — Parcul Carol I, `900 × 900 m`, `45%` mature tree canopy, `0%` cloud)**: Inside the `7.76 km²` triple intersection of Pléiades Neo ∩ KOMPSAT-3A `2021-08-25` ∩ full SPOT 7 `.JP2` *(note: Parcul Izvor's northern half crosses `2021-08-25`'s rotated top scan edge, whereas Parcul Carol I `[427440, 4918150, 428340, 4919050]` is 100% inside all three sensors)*, Role 1 exported all **6 co-registered cutouts** (`pleiades_carol_20230802_{0p30m,0p60m}`, `kompsat_carol_20210825_{0p55m,0p60m}`, `spot7_carol_20210820_{1p50m,0p60m}`). Here KOMPSAT-3A (`2021-08-25`) and SPOT 7 (`2021-08-20`) were acquired **just 5 days apart**, and all three `0p60m` rasters share an identical `1500 × 1501` grid!
- **Verified East Bucharest physics & registration numbers (used in the paper and Supplement S2)**:
  - Un-orthorectified KARI L1G offset (`2022 - 2021`, `AverageHeight = 67.00 m` in 2021 vs. `60.66 m` in 2022): solved uniform translation `dE = +20.786 m, dN = -11.534 m` (**initial L1G offset `23.76 m`**; **tie-point inlier scatter `0.304 m`** across `n = 14` inliers of `22` high-SNR / `32` candidate patches; **leave-one-out tie-point hold-out RMSE `0.312 m`**, median `0.155 m`). On **`28` independent post-export `0p60m` hold-out patches** spanning `8.2 km` (excluding all fit windows), the **median residual shift is `(-0.06 m East, +0.03 m North)`** (median magnitude **`0.57 m` / `0.94 px`**, robust RMSE **`1.08 m` / `1.80 px`** across `25/28` patches, reflecting un-orthorectified L1G terrain undulations around KARI's constant-height projection plane). Fitting a 2D affine model barely changes residual scatter (`0.304 m -> 0.299 m` on tie points; `1.02 m -> 0.97 m` on independent patches, slopes `≤ 0.01–0.11 m/km`), confirming no systematic rotation or scale drift across the East AOI. Aligning before temporal cloud/shadow screening and normalizing cloud whiteness by solar band irradiance (`E_sun`) yielded a **`7.58%`** 2022 Cloud Grade C masked fraction (`100%` of saturated cumulus interiors covered while sparing invariant bright PICF roofs).
  - Viewing geometry (`2021` vs. `2022`, referred to throughout the paper as the **`14.2° vs. 24.5° off-nadir`** pair): spacecraft `off_nadir = 14.21°` / ground `incidence = 15.44°` (`sat_az = 193.54°`) in 2021 vs. `off_nadir = 24.53°` / ground `incidence = 26.74°` (`sat_az = 261.63°`) in 2022. Using the ground incidence angle in `Δd = h · tan(θ_inc)` (and accounting for both tilt and satellite azimuth rotation between passes), a `20 m` tree top undergoes a theoretical **2D vector shift of `9.51 m` (`+8.68 m` East, `-3.90 m` North, azimuth `114.2°` ESE)** in addition to the `+4.55 m` scalar radial difference (`5.52 m -> 10.08 m`).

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

Canopy-height rasters from Role 2 (Scripts 05–06), read by Role 3 (Scripts 08 and 11–14) and the swipe demo.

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
- Model `facebook/dinov3-vitl16-chmv2-dpt-head`, zero-shot; 512 × 512 px chips, 50 % overlap, Hann blending, bfloat16 (float16 overflows in this model: inf outputs).
- Model revision used for every delivered prediction: Hugging Face commit `37130c851a3cf6720f974490707059f5edaeed4e` (PyTorch 2.15 + CUDA, Transformers 5.24, runs of 9 Dec 2026). Precision and revision are in the run logs (`logs/` next to the rasters), not in the raster tags.
- Each scene is reflect-padded by half a chip; the image processor does not resize chips, so every chip keeps the input pixel spacing. Invalid pixels are set to 0 before inference and back to nodata afterwards.
- Tags: `source_file`, `model`, `chip_size_px`, `chip_overlap`, `blend_window`, `bands_rgb`, `stretch`, `input_gsd_m`, `summary`, `created_utc`.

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

### 7.6 Delivered prediction sets

The predictions analysed in the paper were delivered in two subfolders. Their names follow the old numbering (see the note at the top).

| Folder | Contents | Used for |
|--------|----------|----------|
| `data/predictions/req1/` | `kompsat_east_{20210729,20220719}_0p60m_{picf,raw8}_chmv2.tif` (4 files) + `logs/` | RQ2 (Script 13), RQ3 (Script 14), swipe demo |
| `data/predictions/req2/` | Grozăvești `pleiades_groz_20230802_{0p30m,0p60m}`, `spot7_groz_20210820_{1p50m,0p60m}`; Carol I `pleiades_carol_*`, `kompsat_carol_*`, `spot7_carol_*`; `static_wri_chmv2_on_{pleiades_groz,kompsat_carol}_*` + `logs/` | RQ1 (Script 12); Carol delivery checks |

Scripts 12 and 13 take these folders as `--delivery-dir`. The 2021 PICF and RAW8 predictions are identical, because Script 04 changes only the 2022 target scene.

## 8. `data/vectors/`

Role 1 AOIs are confirmed; Role 3 vector schemas follow the current Script 07 contract below. Vector outputs use GeoJSON in EPSG:32635.

| File | Producer | Content | Required attributes |
|------|----------|---------|---------------------|
| `east_overlap_aoi.geojson` | Role 1 | 1 polygon: overlap of the 2021 and 2022 East tiles | — |
| `grozavesti_park_aoi.geojson` | Role 1 | 1 polygon: Parcul Grozăvești study area (661 crowns) | — |
| `carol_park_aoi.geojson` | Role 1 | 1 polygon: Parcul Carol I (`900 × 900 m`) 100%-valid triple-sensor (`0.30 m` / `0.55 m` / `1.50 m`) overlap | — |
| `<source>_buildings_east.geojson` | Role 3 | polygonal building footprints for one validated source label; e.g. OSM → `osm_buildings_east.geojson`, GBA → `gba_buildings_east.geojson`; repeated files with the same label may be combined | `source` (actual source label), `source_labels`, `source_id`, `type=building`, `zone`, `distance_m`, `coverage_status`; source attributes retained |
| `<source>_roads_east.geojson` | Role 3 | polygonal road-surface geometries for one validated source label; e.g. OSM → `osm_roads_east.geojson` | `source` (actual source label), `source_labels`, `source_id`, `type=road`, `zone`, `distance_m`, `coverage_status`; `highway` and other source attributes retained when present |
| `zone1_pure_builtup.geojson` | Role 3 | combined eligible building/road surfaces strictly more than 15 m from mapped vegetation | `source` (actual label, or `multiple` for a deduplicated cross-source geometry), `source_labels`, available `source_id`, `type` (`building` / `road`), `zone`, `distance_m`, `coverage_status` |
| `zone2_canopy_spillover.geojson` | Role 3 | combined eligible building/road surfaces from 0 through 15 m from mapped vegetation, inclusive | `source` (actual label, or `multiple` for a deduplicated cross-source geometry), `source_labels`, available `source_id`, `type` (`building` / `road`), `zone`, `distance_m`, `coverage_status` |
| `unknown_controls.geojson` | Role 3 | building/road surfaces without sufficient vegetation-reference coverage for Zone 1/Zone 2 assignment | same provenance and status properties as the combined zones; `distance_m` may be null |
| `unknown_and_excluded_controls.csv` | Role 3 | audit of unknown and excluded source features | `source_id`, `source_type`, `zone`, `distance_m`, `coverage_status`, `reason` |
| `grozavesti_crowns.geojson` | Role 3 | the 661 delineated tree crowns | `crown_id` (unique integer) |
| `picf_roofs.geojson` | Roles 1 + 2 together (plan, Week 2) | 20–30 (target 25) PICF roofs in the East overlap, see §8.1 | `roof_id` (unique integer), `material` (`concrete` / `asphalt` / `other`) |
| `east_trees_aoi.geojson` | Role 2 (chosen Dec 2026) | zones E01–E07 for the repeat-pass comparison (RQ2) in the East overlap: E01–E05 contextual tree areas from a 9.6 m joint-date vegetation screen, E06 from a 2021 land/water mask, E07 the Theodor Pallady street-tree corridor (40 m buffer) | `area_id` (E01…), `name`, `site_type`, `area_ha`, `reasoning` |

The three AOI paths are in the config and read automatically by Script 06. The paper's RQ3 controls are written by the RQ3 helper scripts into the output folders given on their command lines ([RQ3 and publication scripts](#rq3-and-publication-scripts)); the Script 07 schemas above apply to the general Script 07 workflow.

Script 07 requires a source label in `SOURCE=PATH` for each building or road input. Labels are lowercase filename-safe slugs of at most 48 characters, starting with a letter and containing only letters, digits, `_` or `-`. Exports are named `<source>_buildings_east.geojson` or `<source>_roads_east.geojson`. Different providers are never combined into a file named for only one provider. Exact duplicate surfaces are retained once in combined strata with `source=multiple`, comma-delimited `source_labels`, and `duplicate_source_provenance` containing source IDs and attributes. A source-specific export retains the matching source label and source feature records. If an ID field is supplied, its original value remains in the source properties and the derived `source_id` is source-qualified; without one, Script 07 uses the input row position. Its additional geometry diagnostics are `geometry_repair` and `excluded_components`; a `duplicate_source_provenance` JSON array is written when deduplication combines source records.

Road inputs must be actual polygonal road surfaces. Script 07 does not buffer road centrelines. Centreline buffering requires an explicitly agreed road-width rule; until a width or polygonal surface source is agreed, road-surface classification is unavailable. The `highway` attribute is preserved when present, as are other source properties.

Distance is measured in metres in EPSG:32635. Zone 1 is strictly `distance_m > 15`; Zone 2 is `0 <= distance_m <= 15`. Classification remains `zone=unknown` when the vegetation reference is not asserted complete, a vegetation distance cannot be computed, or the coverage polygon does not cover the feature and its 15 m neighborhood. `coverage_status` records the run-level completeness assertion: the CLI writes `unverified` unless `--coverage-complete` is explicitly supplied and the vegetation layer contains usable polygons; then it writes `verified_present`. An empty vegetation layer stays `unverified`, and a feature may still have `zone=unknown` with `coverage_status=verified_present` when its local coverage polygon is insufficient. Script 08 excludes UNKNOWN/unsupported zones from control summaries. The flag records an operator assertion and does not prove complete vegetation mapping or physically vegetation-free controls.

### 8.1 PICF roofs

**PICF = Pseudo-Invariant Calibration Feature**: a surface whose real appearance did not change
between the 2021 and 2022 East scenes. Any colour difference measured on it comes from imaging
conditions (haze, atmosphere, processing), so Script 04 uses these roofs to correct the 2022 scene
before CHMv2 inference. Without this, RQ2 height differences could partly come from colour, not
from viewing angle.

Selection criteria for each roof polygon:

| Criterion | Why |
|-----------|-----|
| Flat roof, concrete or asphalt / bitumen | looks the same from 14.2° and 24.5°; no tilt or self-shadow |
| Large: at least ~20 × 20 m | many clean pixels (≥ ~1,000 at 0.60 m) |
| Low building, ideally ≤ ~10 m (1–3 storeys) | roofs are shifted by Δd = h · tan(θ_inc) between the scenes (ground-only co-registration); between 14.2° and 24.5° off-nadir (15.4° vs. 26.7° ground incidence), a 10 m roof shifts ~2.3 m radially (~4.8 m in 2D with azimuth rotation), a 30 m roof ~6.8 m radially (~14.3 m in 2D) |
| Polygon drawn ≥ 3–5 m inside the roof edges | the polygon stays on the roof in both scenes despite that shift (≥ 3 m on single-storey roofs, ≥ 5 m on ~10 m roofs) |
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
| `paths.*` | `raw`, `processed`, `predictions`, `vectors`, `figures` (relative to the repo root). `figures` is only the default output folder of Script 09 and is created when that script runs; the figures used in the paper are in `paper/figures/` |
| `aoi.east_overlap`, `aoi.grozavesti_park`, `aoi.carol_park` | AOI GeoJSON paths (Section 8) |
| `model.*` | `hf_id`, `dtype`, `target_gsd_m` (0.60), `chip_size_px` (512), `chip_overlap` (0.5), `blend_window` (hann) |
| `controls.*` | `vegetation_buffer_m` (15), `fpr_thresholds_m` ([1.0, 2.0]) |
| `scenes.*` | tile IDs, dates, off-nadir angles, sun elevations and cloud grades |
| `role1.*` | raw subfolder names, AOI buffers, KOMPSAT radiance constants, cloud-mask and co-registration settings |

The separate reviewed-point displacement workflow is `10_measure_offnadir_displacement.py`; its input fields, pixel-centre convention, ground-translation correction, outputs and limitations are documented in the Role 3 architecture section below.

### 9.1 Role 1 scripts — how to run

```bash
# 1. Parse XML/DIM metadata, compute parallax tan(theta), and write East & Grozavesti AOIs
python src/role1_geospatial/01_parse_metadata_and_overlap.py

# 2. Build 2022 Grade-C cloud/shadow mask and solve flat-ground sub-pixel shift (2022 -> 2021)
python src/role1_geospatial/02_cloud_mask_and_coregister.py

# 3. Single-pass warp & stack native + 0.60 m cutouts (1=R,2=G,3=B,4=NIR) and per-grid cloud masks
python src/role1_geospatial/03_resample_and_export_cutouts.py

# 3b. Propose & visually verify 25 stratified PICF flat roofs (asphalt + concrete) for Script 04
python src/role1_geospatial/03b_suggest_picf_roofs.py
```

## 10. Role 2 scripts — how to run

Setup (from the repo root):

```bash
pip install -r requirements.txt pytest
huggingface-cli login        # only for Script 05 with the real model; accept the gated licence first
```

Script 05 with the real model needs an NVIDIA GPU with bfloat16 support (RTX 30xx or newer, ~4–6 GB VRAM; otherwise float32) or Colab; everything else runs anywhere.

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
and in uint8 levels). The headline leave-one-roof-out number is `picf_loo` → `mae_roof_mean_after`.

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
| `--chip`, `--overlap`, `--blend`, `--dtype` | override the config defaults (512, 0.5, `hann`, `bfloat16`) |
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

### 10.5 Swipe demo

`src/role2_modeling/swipe_demo/build_swipe_demo.py` builds one self-contained HTML page (Leaflet inlined, data embedded) that swipes between the 2021 (14.2°) and 2022 (24.5°) East predictions, with a difference view, a PICF ↔ RAW8 toggle and E01–E07 zone cards whose numbers are copied from paper Table II.

```bash
python src/role2_modeling/swipe_demo/build_swipe_demo.py --synthetic      # pipeline check, no data needed
python src/role2_modeling/swipe_demo/build_swipe_demo.py \
    --zones data/vectors/east_trees_aoi.geojson \
    --right-raw8 data/predictions/req1/kompsat_east_20220719_0p60m_raw8_chmv2.tif
```

Output goes to `data/demo/` (git-ignored): the page contains derived predictions and, with `--rgb-*`, licensed imagery, so it must not be committed or published. All options, keyboard controls and the video shot list are in [`swipe_demo/README.md`](src/role2_modeling/swipe_demo/README.md).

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

## Role 3 architecture and scope

Role 3 validates upstream hand-offs and produces reproducible spatial audit products from supplied imagery, vectors and prediction rasters. It does not acquire or modify imagery, alter Role 2 predictions, or perform CHMv2 inference. Scripts 07–09 were the original planned control-construction, scoring and figure workflow. RQ2 (repeat pass) required prediction/grid/cloud/area validation, paired vertical comparison and horizontal diagnostics; RQ1 (resolution) required imagery-resolution preflight and full prediction-delivery validation. Scripts 10–13 were added for these requirements, and Script 14 with the RQ3 helper scripts for the built-surface controls. The distance benchmark checks the indexed control-distance implementation using synthetic geometry only.

All three research questions were run on the study data and are reported in the paper. The paper's RQ3 numbers come from OSM building footprints split by two-date NDVI and scored by Script 14 (`acquire_rq3_osm.py` → `prepare_rq3_vegetation.py` → `14_analyze_rq3_negative_controls.py`), plus a small reviewed road-interior sample (`publication/digitize_rq3_road_interiors.py`, `score_rq3_reviewed_roads.py`). Script 07, Script 08 control scoring, Script 09 control figures and the distance benchmark remain general interfaces for polygon-based controls; they did not produce the paper's RQ3 numbers.

Default config and configured directory paths resolve from the repository root. Explicit relative CLI paths generally resolve from the working directory; Script 07 resolves relative vector inputs under its vector base. Run examples from the repository root. Defaults that depend on shared values read `config/paths_and_constants.yaml`. Use `--help` for the installed CLI; the examples and flags below were checked against the current source. Use new output directories for reproducible runs. Scripts 07 and 08 protect existing derived outputs unless `--overwrite` is supplied; Script 09 may replace same-named figure/index/note files. Scripts 12–13 reject existing output paths; Script 11 permits an existing empty directory and permits nonempty directories only with `--overwrite`; Script 10a offers `--overwrite`; Script 10b writes into its specified directory and has no overwrite guard; the benchmark writes the requested file and requires its parent directory to exist.

## Role 3 script map and contracts

| Script | Research question / purpose | Inputs and contract | Outputs / downstream use |
|---|---|---|---|
| `07_build_stratified_controls.py` | RQ3: construct operational built-up strata by distance to mapped vegetation. | Requires at least one `--buildings SOURCE=PATH` and `--vegetation PATH`; optional repeated `--roads SOURCE=PATH` must contain actual polygonal surfaces, and `--vegetation-coverage PATH` supports local completeness. Vector inputs need CRS metadata and polygonal geometry. Metric operations use configured `crs`; IDs combine source, type, canonical-path hash, source ID/row. | Source-specific building/road GeoJSON; `zone1_pure_builtup.geojson`, `zone2_canopy_spillover.geojson`, `unknown_controls.geojson`, `unknown_and_excluded_controls.csv`, `geometry_diagnostics.json`. Zone files feed Script 08. |
| `08_score_crowns_and_controls.py` | RQ1 crown scoring and RQ3 control scoring. | Optional `--crowns` requires unique `crown_id`; repeatable layer list `--controls PATH [PATH ...]` requires `source_id`, `zone`, `coverage_status`; `--predictions PATH...` or configured prediction discovery; repeatable `--prediction-cloud-mask STEM=PATH` assigns a mask to each prediction (exact grid, 1 excludes); a shared `--cloud-mask` is applied only to predictions on an identical grid; `--cloud-mask-already-applied` skips mask application. Prediction is one-band float32 GeoTIFF in configured CRS, metres, band description `canopy_height_m`, NoData −9999; nonfinite and all-NoData rasters fail. Valid zero and negative finite values are retained. | Per-layer feature CSVs, `all_feature_statistics.csv`, `paired_crown_disagreement.csv`, `control_threshold_summary.csv`, `run_provenance.json`. Crown pairs use median predictions and explicit B-minus-A difference. Script 09 consumes the tables; Scripts 11 and 12 reuse its validation/scoring functions. |
| `09_generate_paper_figures.py` | RQ1 crown distributions/pairs and RQ3 control distributions. | `--input-dir` points to Script 08 CSV outputs; `--output-dir` overrides configured figure directory; `--config` selects YAML. Empty/missing input tables produce no data plot. Control plots require eligible zones and verified coverage fields. | `crown_prediction_distributions.png`, `paired_crown_prediction_disagreement.png`, pair-specific Bland–Altman PNGs, optional `control_zone_prediction_distributions.png`, `figure_index.csv`, `scientific_methods_and_limitations.md`. Descriptive prediction agreement only. |
| `10_audit_offnadir_effects.py` (10a) | RQ2: calculate hypothetical relief vectors and inspect independent flat-ground registration evidence. | Defaults to Role 1 `scene_metadata.csv`, `registration_validation_east.json`, and `coregistration_east.json` (the co-registration fit is optional: read only if it exists); flags `--config`, `--metadata`, `--registration`, `--coregistration`, `--heights`, required `--output-dir`, optional `--overwrite`. Metadata needs scene IDs, `incidence_deg`, `sat_azimuth_deg`, `off_nadir_deg`; registration JSON needs the expected independent-holdout method and consistent point count. | `offnadir_audit.json`, `theoretical_relief.png`, `independent_ground_residuals.png`. Uses incidence for relief and records spacecraft off-nadir separately. Script 13 imports its `displacement()` helper. Theoretical values are not measured crown movement. |
| `10_measure_offnadir_displacement.py` (10b) | RQ2: measure reviewed paired point-feature positions and separate median ground translation from relative elevated-feature displacement. | Required reference/comparison images, selected band numbers, observation CSV and one metadata JSON per image; optional projected metric `--analysis-crs` and `--min-ground-points` (default 3). CSV requires `point_id`, `feature_class`, four zero-based pixel coordinates and `quality_status`; IDs unique. Metadata requires `acquisition_id`, `sensor`, `metadata_source`; supplied azimuth requires convention/source. Each raster must have CRS, invertible affine, positive dimensions and selected valid band. | Paired displacement CSV, ground/elevated summary JSONs, displacement GeoJSON, methods/provenance JSON and figures only when accepted observations support them. Does not automatically match imagery or infer height. This optional workflow is distinct from Script 13's correlation diagnostics. |
| `11_analyze_resolution_sensitivity.py` | RQ1: preflight native/coarse imagery and crown support for same-acquisition Pléiades; optional SPOT imagery and prediction checks. | Required `--crowns` GeoJSON with unique non-null `crown_id`; `--native`/`--coarse` default to configured Grozăvești Pléiades pair. Optional `--source-pleiades`, `--spot-native`, paired `--predictions NATIVE COARSE`; `--config`, required `--output-dir`, optional `--overwrite`. Images require >=3 bands and EPSG:32635; tagged pair identity/date and 0.30/0.60 m resolution are checked; predictions must exactly match their imagery grids and Script 08 contract. | `resolution_preflight.json`; when predictions supplied, validation CSVs and `paired_resolution_disagreement.csv`. Uses Script 08 validation. Its optional prediction-scoring route overlaps Script 12; use Script 11 for image preflight and Script 12 for the full extracted prediction delivery. |
| `12_audit_rq2_delivery.py` | RQ1: validate a complete delivered prediction folder and score Grozăvești Pléiades and SPOT crown pairs. | Required `--delivery-dir` and absent `--output-dir`; optional `--image-dir`, `--crowns`, `--config`, `--max-height-m` (default 96 m, validation bound only). Default imagery/vectors use configured processed/vector paths. Requires 661 unique crown IDs in EPSG:32635. Each prediction is checked blockwise for one-band float32, CRS, NoData, description, units, finite values, provenance tags and exact imagery-grid match. | Prediction validation JSON, whole-cutout statistics, per-raster edge-profile CSVs, per-sensor Script 08 outputs, crown-support/quantile and paired-sensitivity CSVs, summary JSON and paired-crown figures. Does not rewrite prediction or imagery rasters. |
| `13_analyze_rq1_offnadir_predictions.py` | RQ2: validate four existing East predictions; compare vertical sensitivity, PICF/RAW8 and exploratory horizontal patterns. | Required `--delivery-dir`, `--areas`, absent `--output-dir`; exactly four expected PICF/RAW8 files and E01–E07 polygons with unique `area_id`. Optional `--horizontal-only`, `--no-height-threshold`, `--baseline-horizontal`, `--vegetation-mask`, `--metadata`, `--area-csv`, `--image-dir`, `--cloud-mask`, `--config`, and height/shift/correlation thresholds. Prediction rasters must share grid and meet the Role 2 raster contract. Cloud-mask grid/values and optional categorical class metadata are validated. | Prediction/area/cloud/mask validation JSON, per-condition and common-valid coverage, PICF/RAW8 vertical CSVs, ablation CSV, horizontal diagnostics CSV/NPZ/PNG, provenance, summary and methods note. Vertical and ablation support uses common valid pixels; horizontal correlation remains quality-gated and exploratory. |
| `14_analyze_rq3_negative_controls.py` | RQ3: score NDVI-stratified built-surface controls on common support. | `--controls-dir` (output of `prepare_rq3_vegetation.py`, one `threshold_<t>/` folder per NDVI threshold with `zone1_pure_builtup.geojson`, `zone2_canopy_spillover.geojson` and `vegetation_protocol.json`), `--ndvi-thresholds`, `--predictions` (the four East rasters), `--cloud-mask`, `--surface-kind building\|road`, `--output-dir`, `--overwrite`, `--config`. | `pooled_control_statistics.csv` (unique-pixel `>1 m` / `>2 m` rates by zone and prediction), `control_feature_counts.csv`, `paired_date_changes.csv`, `provenance.json`, `SUMMARY.md`. Operational exceedance, not verified false positives. |
| `benchmark_control_distances.py` | RQ3 software check: benchmark indexed nearest-vegetation distance against exact union distance on deterministic synthetic geometries. | Required `--output PATH`; uses generated synthetic geometry, fixed random seed and repeated timings. It is not an input-data analysis. | JSON with timings, max distance discrepancy and classification equality; no study-area output. |

### Script 07 CLI and classification details

```bash
python src/role3_audit/07_build_stratified_controls.py --help
python src/role3_audit/07_build_stratified_controls.py \
  --buildings osm=buildings.geojson --roads osm=road_surfaces.geojson \
  --vegetation vegetation.geojson --vegetation-coverage vegetation_extent.geojson \
  --coverage-complete --id-field feature_id --output-dir controls-run
```

Supported flags are `--config`, repeatable `--buildings`/`--roads`, `--vegetation`, `--vegetation-coverage`, `--vectors-dir`, `--processed-dir`, `--coverage-complete`, `--id-field`, `--output-dir`, `--overwrite`. Relative vectors resolve by `--vectors-dir` > `ROLE3_VECTORS_DIR` > configured `paths.vectors`; derived outputs default to `<paths.vectors>/role3`. Source labels are lowercase filename-safe slugs. Exact duplicate surfaces are deduplicated while source IDs and attributes are retained in provenance. Zone 1 is strictly > configured vegetation buffer (15 m in current YAML); Zone 2 includes 0 through 15 m. Missing, empty or lossy vegetation/coverage support fails closed to UNKNOWN/unverified. Road centerlines are never buffered without an approved width. Output CRS is configured metric CRS, currently EPSG:32635.

### Scripts 08–09 scoring and figure data flow

```bash
python src/role3_audit/08_score_crowns_and_controls.py --help
python src/role3_audit/08_score_crowns_and_controls.py \
  --crowns data/vectors/grozavesti_crowns.geojson \
  --controls controls-run/zone1_pure_builtup.geojson controls-run/zone2_canopy_spillover.geojson \
  --predictions data/predictions/scene_a_chmv2.tif data/predictions/scene_b_chmv2.tif \
  --output-dir score-run
python src/role3_audit/09_generate_paper_figures.py \
  --input-dir score-run --output-dir figure-run
```

Script 08 flags are `--config`, `--crowns`, `--controls` (one or more paths per option), `--overwrite`, `--predictions` (zero or more explicit paths; otherwise configured discovery), `--cloud-mask`, repeatable `--prediction-cloud-mask STEM=PATH` (not combinable with `--cloud-mask-already-applied`), `--cloud-mask-already-applied`, `--output-dir`, and `--thresholds` (default from YAML). Feature CSVs retain a stable header when empty. Existing nonempty scoring directories require `--overwrite`; duplicate prediction stems and duplicate control paths fail to prevent output collisions. Control summaries keep zones and predictions separate; overlapping polygons can repeat pixel support, so the feature-weighted output is not a union-area estimate. Script 09 flags are `--config`, `--input-dir`, and `--output-dir`; it reads the Script 08 aggregate tables and omits unsupported plots rather than emitting placeholders.

### RQ1, RQ2 and RQ3 data flow

- **RQ1 (resolution):** Script 11 preflights the native/coarse same-acquisition imagery, per-band values/saturation and crown support. Script 12 independently validates the delivered prediction rasters against their source-image grids, then calls Script 08 for original-grid crown summaries and paired crown differences. Script 12 writes paired sensitivity plots; Script 09 separately generates reusable distribution and agreement figures from scoring tables, so select the needed products to avoid redundant illustrations. Pléiades 0.30/0.60 m is the controlled pair; SPOT 1.50/0.60 m is upsampling/representation sensitivity; Carol is delivery-level exploratory only without a crown layer. WRI is a separate model product, never independent height truth.
- **RQ2 (repeat pass):** Script 13 validates the four existing 2021/2022 PICF/RAW8 prediction rasters, common CRS/grid, NoData/finite/value bounds, cloud exclusion, and E01–E07 area coverage. It calculates 2022-minus-2021 vertical differences and PICF-versus-RAW8 ablation on shared valid support; correlation diagnostics use the same predictions and can optionally constrain support using a declared categorical vegetation mask. The mask is checked for class meanings, CRS and integer alignment; only its declared tree class contributes. The mask is a screening layer, not validated crown truth. Script 10a supplies incidence/azimuth-based theoretical relief separately. Script 10b is an optional independent reviewed-point workflow and is not a dependency of Script 13.
- Prediction disagreement and control exceedance are not absolute accuracy. Absolute height accuracy requires independent height references. - **RQ3 (built surfaces):** `acquire_rq3_osm.py` retrieves OSM building candidates and excludes footprints that touch the PICF-fitting roofs; `prepare_rq3_vegetation.py` splits them into Zone 1 / Zone 2 / unknown by distance to two-date radiance NDVI at each threshold (0.10, 0.20, 0.30), without using predictions; Script 14 scores the four East predictions on unique common-valid pixels. Roads use the reviewed road-interior patches instead of OSM centrelines, because the centreline cohort (`expand_rq3_road_controls.py`) failed optical validation.

Script 11 flags are `--config`, `--native`, `--coarse`, required `--crowns`, optional `--source-pleiades`, `--spot-native`, paired `--predictions`, required `--output-dir`, and `--overwrite`. It writes `resolution_preflight.json`; predictions add `validation_<prediction>.csv` and, if preflight permits, `paired_resolution_disagreement.csv`. Script 12 flags are `--config`, required `--delivery-dir`, optional `--image-dir`/`--crowns`, required `--output-dir`, and `--max-height-m`; its output path must not already exist. Script 13 flags are `--config`, required `--delivery-dir`, `--areas`, `--output-dir`, and optional `--horizontal-only`, `--no-height-threshold`, `--baseline-horizontal`, `--vegetation-mask`, `--metadata`, `--area-csv`, `--image-dir`, `--cloud-mask`, `--max-height-m` (60), `--max-shift-m` (30), `--canopy-threshold-m` (2), and `--min-correlation-pixels` (1000). Use a new `--output-dir` for every Script 13 run. The full filenames, raster class contracts and failure checks are recorded in each script's argparse help and the source-level contracts summarized above.

### Script 10 inputs, coordinate conventions and physics

Script 10a flags: `--config`, `--metadata`, `--registration`, `--coregistration`, `--heights` (default 0, 10, 20, 30 m), required `--output-dir`, optional `--overwrite`. Scene metadata uses `scene_id`, `incidence_deg`, `off_nadir_deg`, and `sat_azimuth_deg`; registration validation contains a method label, summary counts and point records with `dE_residual_m`/`dN_residual_m`. It verifies the independent-holdout method and count consistency. Outputs are `offnadir_audit.json`, `theoretical_relief.png`, and `independent_ground_residuals.png`. Relief uses height × tan(ground incidence), directed away from the satellite azimuth; off-nadir remains a separately reported spacecraft angle. Existing aligned masks/rasters are not shifted again.

Script 10b required flags: `--reference-image`, `--comparison-image`, `--observations`, `--reference-band`, `--comparison-band`, `--reference-metadata`, `--comparison-metadata`, `--output-dir`; optional `--analysis-crs` (default EPSG:32635) and `--min-ground-points` (default 3). Required observation fields are `point_id`, `feature_class`, `reference_col`, `reference_row`, `comparison_col`, `comparison_row`, `quality_status`; optional `object_id`, `reviewer`, `notes`. Pixel coordinates are zero-based indices evaluated at pixel centres through each image's own affine. Only accepted ground/elevated records enter summaries; invalid/rejected rows retain exclusion reasons. Outputs are `paired_observation_displacements.csv`, `ground_registration_summary.json`, `elevated_displacement_summary.json`, `displacement_vectors.geojson`, `methods_and_provenance.json`, and supported figures. No automatic matcher, height retrieval or causal angle attribution is implemented. This workflow has no output overwrite guard; choose a fresh directory.

### Review traceability: first Role 3 PR

The first review of PR #5 found nine issues and a second review found three more. All twelve are fixed in the current source with regression tests; the review threads are resolved and PR #5 was merged on 11 December 2026.

| Finding | Correction in current implementation | Regression coverage |
|---|---|---|
| Duplicate source IDs across files/types | Script 07 IDs include source/type/canonical input path hash/original ID/row; provenance records source file and row. | `test_pr_repairs.py`, `test_07_production_cli.py`, `test_07_source_exports.py` |
| Script 08 could not consume both control zones in one run | `--controls` accepts multiple layers and writes distinct per-layer CSVs. | `test_pr_repairs.py`, `test_role3_synthetic_e2e.py` |
| Wrong default vectors directory | Relative vector resolution follows CLI > environment > configured `paths.vectors`; unused legacy `DEFAULT_VECTORS` was removed from Script 08. | `test_pr_repairs.py` |
| Quadratic projected-feature lookup | Script 07 builds a source-ID dictionary for lookup. | `test_pr_repairs.py` multifile/reproducibility case |
| Discarded vegetation could permit false Zone 1 eligibility | Geometry loss globally downgrades vegetation completeness; affected controls remain unverified/UNKNOWN. | `test_pr_repairs.py` geometry-loss cases |
| Coverage geometry was not repaired | Script 07 repairs coverage polygons and records discarded/repaired counts. | `test_pr_repairs.py` invalid-coverage and loss cases |
| Script 09 could fail on empty Script 08 tables | Empty CSV reads are handled and Script 08 writes stable headers for empty statistics. | `test_pr_repairs.py`, `test_09_generate_paper_figures.py` |
| Control plots combined different prediction rasters | Script 09 groups by prediction × zone and reports plotted row counts. | `test_pr_repairs.py` figure grouping/count test |
| City-scale distances lacked spatial indexing | Script 07 uses Shapely `STRtree.nearest`; synthetic test compares against exact union distances and zone boundaries. | `test_pr_repairs.py` distance equivalence; `benchmark_control_distances.py` benchmark |
| A shared cloud mask was applied to predictions on different grids (second review) | Script 08 takes per-prediction `--prediction-cloud-mask STEM=PATH`; a shared mask is applied only to identical grids, other predictions are scored without it and recorded as `shared_mask_skipped_grid_mismatch`; `run_provenance.json` lists `cloud_masks_by_prediction`. | `test_pr5_followup.py` |
| Script 10a failed without the optional co-registration fit (second review) | The default `coregistration_east.json` is read only if it exists; a missing fit gives `null` fields, while an explicitly given missing path still fails. | `test_pr5_followup.py` |
| The competitor margin only searched the local refinement window (second review) | Script 13 searches the whole coarse surface outside the coarse peak's 3×3 neighbourhood and adds the CSV fields `ambiguity_competitor_scope`, `ambiguity_competitor_count`, `best_competing_coarse_correlation`, `ambiguity_exclusion_halfwidth_px`, `local_refinement_halfwidth_px`. The paper's primary margins use the earlier local-window definition; the full-surface margin is reported separately in Supplement S2. | `test_pr5_followup.py` |

Script 07 needs Shapely 2 (top-level `STRtree` import and index-returning `nearest`). `requirements.txt` lists `shapely` without a minimum version, so install Shapely 2 or newer.

### RQ3 and publication scripts

These scripts produced the paper's RQ3 results, robustness checks, tables and figures. Run each with `--help` for the full flag list. The `publication/` scripts read saved outputs from `reports/role3/`, whose folder names use the old numbering (`RQ1` = repeat pass, `RQ2` = resolution). That folder is kept locally and is not in the repository.

| Script | Purpose | Main inputs → outputs |
|---|---|---|
| `acquire_rq3_osm.py` | Acquire OSM building (and road) candidates for the East AOI; network access only with `--download`. | `--aoi`, `--exclude-picf-roofs`, `--output-dir` → raw Overpass response and query, projected AOI-clipped GeoJSON, `osm_buildings_evaluation.geojson`, `picf_building_exclusions.json`, `osm_acquisition.json` |
| `prepare_rq3_vegetation.py` | Build prediction-independent Zone 1 / Zone 2 / unknown strata from two-date radiance NDVI. | `--images`, `--cloud-mask`, `--metadata`, `--buildings`, `--thresholds` → `threshold_<t>/{all_controls,zone1_pure_builtup,zone2_canopy_spillover,unknown_controls}.geojson`, `vegetation_protocol.json` (input of Script 14) |
| `rq3_pixel_metrics.py` | Library: unique-pixel summaries on joint prediction-valid support (used by Script 14 and the road scripts). | — |
| `prepare_rq3_visual_review.py` | Draw outcome-stratified building cases for visual review; blind optical panels first, prediction overlays as a separate second pass. | `--controls-dir`, `--images`, `--predictions` → review panels under the git-ignored `data/` crop folder |
| `expand_rq3_road_controls.py` | Exploratory OSM-centreline road sampling strips (600 segments, two sampling widths) from cached OSM only. Excluded from inference in the paper because it failed source-date optical validation. | `--cached-osm-dir`, `--sampling-widths`, `--sample-count`, `--seed` → sampled strips and scores |
| `publication/digitize_rq3_road_interiors.py` | Freeze the 12 road-interior patches drawn on RGB panels before prediction overlays were inspected, then score them. | `--patches-json` → patch GeoJSON, scores, review crops |
| `score_rq3_reviewed_roads.py` | Score only the road patches accepted by every listed reviewer (A/B and A/B/C in paper Table III); uncertain or missing decisions are rejected. | `--decisions`, `--reviewer-tables`, `--predictions` → zone summaries |
| `prepare_point_review.py` | Offline paired-image page for placing the RQ2 point correspondences used by Script 10b. | `--reference-image`, `--comparison-image`, `--candidates` → local HTML page and CSV export |
| `publication/analyze_existing.py` | Recompute descriptive RQ1 fits and reviewer analyses from saved outputs; draws the regression figures (`<sensor>_product_regression.png`, in the paper as `paper/figures/rq2_*_regression.png`, old numbering). | saved Script 12 outputs → tables and figures |
| `publication/rerun_tables.py` | Saved-product sensitivity reruns: `--part crowns` (RQ1 fits, support filtering, block resampling) or `--part horizontal` (RQ2 competitor-radius rerun, `--exclusion-radii-m`, default 1 3 5 10). | saved outputs → Supplement S2–S3 tables |
| `publication/ndvi_robustness.py` | RQ2 NDVI-only screen over the full East overlap (16 × 16 blocks, NDVI > 0.35 in both dates), with no height-based selection. | East imagery and predictions → overlap-wide differences |
| `publication/analyze_reviewed_points.py` | Reproduce the E07 manual point audit and ground-subset sensitivity from the preserved exports. | reviewed point CSV/JSON → `RESULTS.json` and CSVs |
| `publication/summarize_followup.py` | Summarize the reviewed vectors and the AI-assisted image-point review (human-checked; not a second human review). | reviewed outputs → summary |
| `publication/make_study_area_map.py` | Paper Fig. 1, vectors only (no imagery). | `python make_study_area_map.py <vectors_dir> <out_stem>` → `<out_stem>.pdf/.png` (300 dpi) |

### Reproducibility and validation commands

```bash
python -m pytest -q src/role3_audit/tests
python -m py_compile src/role3_audit/*.py src/role3_audit/tests/*.py
git diff --check
```

The Role 3 tests use synthetic fixtures for geometry boundaries/repair, missing and invalid support, raster grid/NoData/value contracts, scoring, figures, RQ2 correlation and mask behavior, RQ1 delivery validation, physics and end-to-end data flow. They are software tests, not Bucharest observations. No Role 3 script invokes CHMv2 inference, and only `acquire_rq3_osm.py --download` uses the network. The synthetic distance benchmark is explicitly not a study-area performance result.

### Table fields, run parameters and examples

Role 3 uses Python 3.10+, NumPy, Rasterio, GeoPandas, Shapely 2, PyProj, PyYAML, pandas and Matplotlib; pytest is needed for tests. pandas is supplied transitively by GeoPandas in the current environment. Scripts 11/12 dynamically load Script 08 from the sibling path; Script 13 loads Script 10a from its sibling path. Keep this script set together. No direct inference/model dependency is imported by Role 3. `--processed-dir` in Script 07 is currently a reserved, unused CLI argument; it does not enable raster vegetation ingestion or NDVI calculation. Vegetation polygons must be supplied explicitly.

The Script 08 feature-table header is `feature_id`, `prediction_id`, `prediction_path`, `layer_kind`, `sensor`, `scene`, `resolution_m`, `geometry_valid`, `exclusion_reason`, `coverage_status`, `zone`, `total_pixel_count`, `in_raster_pixel_count`, `valid_pixel_count`, `valid_pixel_fraction`, `mean_m`, `median_m`, `std_m`, `p95_m`, `max_m`, plus `fraction_above_<threshold>m`. Sampling uses pixel centres; valid fraction includes feature support outside the raster in its denominator. Per-layer files are `crowns_<prediction-stem>.csv` and `controls_<layer-stem>_<path-hash>_<prediction-stem>.csv`. The pairs table includes `crown_id`, `prediction_a`, `prediction_b`, per-side sensor/scene/resolution/valid support, `median_height_a_m`, `median_height_b_m`, `pair_mean_m`, and `median_height_difference_b_minus_a_m`. Pair ordering follows input prediction order (or sorted discovery); Script 12 passes native first and resampled second, giving 0.60 m minus native. The paper reports finer minus coarser (Δ = H_fine − H_coarse), so its Pléiades values are the negated Script 12 values and its SPOT values equal them. Control summary columns are `prediction_id`, `zone`, `eligible_feature_count`, `valid_pixel_count`, `summary`, and `fraction_valid_pixels_above_<threshold>m`.

Script 12 writes `prediction_validation.json`, `whole_cutout_statistics.csv`, `edge_profile_<prediction-stem>.csv` (axis, pixel index, valid count and mean), and `rq2_summary.json`. Sensor subdirectories contain Script 08 tables plus `crown_support_and_quantiles.csv` (sampled area and a P95-support flag) and `paired_crown_sensitivity.csv` (pair fields plus absolute median difference). Sensor figures are `<sensor>_crown_sensitivity.png`. Range bounds reject products for review; they never clamp predictions. Script 08 preserves negative finite predictions; Scripts 12/13 flag negative values as outside their explicit review bounds. Preflight failures in Script 11 and blocked comparisons in Script 12 can be recorded in JSON while the CLI still exits 0; downstream users must inspect status/failure fields, not only the process exit code. Raw Pléiades representation/clipping and independently verified SPOT band ordering remain upstream provenance limitations. Carol date/sensor/processing differences and absence of crowns prevent a controlled crown-level comparison.

Script 13 expects `kompsat_east_20210729_0p60m_picf_chmv2.tif`, `kompsat_east_20220719_0p60m_picf_chmv2.tif`, and the corresponding two `_raw8_chmv2.tif` files. Optional area CSV needs `Area ID`; its E01–E07 IDs must match GeoJSON `area_id`. Outputs include `prediction_validation.json`, `tree_area_validation.json`, `cloud_mask_validation.json`, `rq1_provenance.json`, `rq1_summary.json`, `methods_and_limitations.md`, `horizontal_displacement_exploratory.csv`, `correlation_surface_<area_id>.npz`, `correlation_<area_id>.png`, and `theoretical_vs_empirical_exploratory.png`. Full runs also write `vertical_comparison_picf.csv`, `vertical_comparison_raw8.csv`, `picf_ablation_by_area.csv`, `per_condition_coverage.csv`, `common_valid_coverage.csv` and vertical maps/distributions. Masked runs add `vegetation_mask_validation.json` and `vegetation_mask_coverage.csv`; a baseline adds `horizontal_comparison_with_previous.csv` joined one-to-one by `area_id`.

The optional vegetation raster must be one-band uint8, described as `tree_class`, NoData 255, in the prediction CRS, north-up and integer aligned in scale/origin. `CLASSES` must declare 0=no tree, 1=tree, 2=excluded cloud/shadow, 255=NoData using the delivered metadata syntax. Only class 1 is resampled in memory to prediction windows by nearest neighbour; uncovered pixels remain excluded. The delivered 9.6 m joint-date/model-assisted screening mask is not independent crown truth. `--horizontal-only` omits vertical tables and figures but still validates inputs and checks the 2021 PICF/RAW8 identity. Correlation requires peak >=0.20, PSR >=3, nonadjacent peak margin >=0.10 and no search-boundary hit. A `proxy_candidate` is still subject to vegetation/image review; an unsuitable peak is not measured displacement. The sign is target (2022) minus reference (2021). Height thresholds and theoretical relief are separate from observed movement.

The examples below need locally supplied inputs. Reviewed-observation CSVs, per-image JSON files and the screening mask are placeholders, not files in the repository.

```bash
python src/role3_audit/10_audit_offnadir_effects.py --output-dir physics-new
python src/role3_audit/10_measure_offnadir_displacement.py \
  --reference-image reference.tif --comparison-image comparison.tif \
  --reference-band 1 --comparison-band 1 --observations reviewed_points.csv \
  --reference-metadata reference.json --comparison-metadata comparison.json \
  --output-dir points-new
python src/role3_audit/11_analyze_resolution_sensitivity.py \
  --crowns data/vectors/grozavesti_crowns.geojson --output-dir preflight-new
python src/role3_audit/12_audit_rq2_delivery.py \
  --delivery-dir data/predictions/req2 --output-dir delivery-new
python src/role3_audit/13_analyze_rq1_offnadir_predictions.py \
  --delivery-dir data/predictions/req1 \
  --areas data/vectors/east_trees_aoi.geojson --output-dir rq1-new
python src/role3_audit/13_analyze_rq1_offnadir_predictions.py \
  --delivery-dir data/predictions/req1 \
  --areas data/vectors/east_trees_aoi.geojson \
  --vegetation-mask path/to/east_tree_mask_10m.tif \
  --horizontal-only --baseline-horizontal rq1-new/horizontal_displacement_exploratory.csv \
  --output-dir rq1-screened-new
python src/role3_audit/benchmark_control_distances.py --output /tmp/control-benchmark-new.json
```

Use an existing local Python environment; these examples install and download nothing. For Fish use `set -gx MPLCONFIGDIR /tmp/role3-mpl` and `set -gx OPENBLAS_NUM_THREADS 1` before test or figure commands. Script 10b requires accepted independent ground/elevated points and per-image metadata, with no substitution from predictions or Grozăvești crowns. Median ground correction is subtracted only with sufficient accepted ground points; no automatic outlier removal occurs, and raw-only status is retained otherwise. Its vectors use zero-based pixel centres (`col+0.5`, `row+0.5`) and bearings clockwise from projected grid north.
