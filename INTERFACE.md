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
| 07 `build_stratified_controls` | Role 3 | building polygons, polygonal road surfaces, vegetation polygons and vegetation-reference coverage | source-specific building/road vectors, combined Zone 1/Zone 2/unknown controls, exclusion audit |
| 08 `score_crowns_and_controls` | Role 3 | `predictions/`, `vectors/` | statistics tables |
| 09 `generate_paper_figures` | Role 3 | tables, predictions | `figures/` |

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
- **How Roles 2 & 3 should run RQ2 (Scale / GSD Sensitivity)**:
  1. **Individual Crown Level (`groz` — 661 Parcul Grozăvești crowns)**: Run & score **Pléiades Neo (`0.30 m` vs. `0.60 m`)**, **SPOT 7 (`1.50 m` vs. `0.60 m`)**, and **Static Meta/WRI CHMv2 (`~0.85 m`)** across `grozavesti_crowns.geojson` (already exported in `EPSG:32635` by Script 01).
  2. **True 3-Sensor Same-Park Overlap (`carol` — Parcul Carol I, `900 × 900 m`, `45%` mature tree canopy, `0%` cloud)**: Inside the `7.76 km²` triple intersection of Pléiades Neo ∩ KOMPSAT-3A `2021-08-25` ∩ full SPOT 7 `.JP2` *(note: Parcul Izvor's northern half crosses `2021-08-25`'s rotated top scan edge, whereas Parcul Carol I `[427440, 4918150, 428340, 4919050]` is 100% inside all three sensors)*, Role 1 exported all **6 co-registered cutouts** (`pleiades_carol_20230802_{0p30m,0p60m}`, `kompsat_carol_20210825_{0p55m,0p60m}`, `spot7_carol_20210820_{1p50m,0p60m}`). Here KOMPSAT-3A (`2021-08-25`) and SPOT 7 (`2021-08-20`) were acquired **just 5 days apart**, and all three `0p60m` rasters share an identical `1500 × 1501` grid!
- **Verified East Bucharest physics & registration numbers for Paper §2, §3 & §4**:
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

The three AOI paths are in the config and read automatically by Script 06.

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
| `paths.*` | `raw`, `processed`, `predictions`, `vectors`, `figures` (relative to the repo root) |
| `aoi.east_overlap`, `aoi.grozavesti_park`, `aoi.carol_park` | AOI GeoJSON paths (Section 8) |
| `model.*` | `hf_id`, `dtype`, `target_gsd_m` (0.60), `chip_size_px` (512), `chip_overlap` (0.5), `blend_window` (hann) |
| `controls.*` | `vegetation_buffer_m` (15), `fpr_thresholds_m` ([1.0, 2.0]) |
| `scenes.*` | tile IDs, dates, off-nadir angles, sun elevations and cloud grades |
| `role1.*` | raw subfolder names, AOI buffers, KOMPSAT radiance constants, cloud-mask and co-registration settings |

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
