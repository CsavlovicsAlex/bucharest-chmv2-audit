# Role 1 — Geospatial Data & Optical Physics

| Script | What it does | Status |
|--------|--------------|--------|
| `01_parse_metadata_and_overlap.py` | parse `_Aux.xml` / `DIM_*.XML` / `SPOT7_*`, compute `tan(θ_inc)` (ground incidence) & 2D parallax shift vectors, export `east_overlap_aoi.geojson`, `grozavesti_park_aoi.geojson` & `carol_park_aoi.geojson` in `EPSG:32635` | done, tested offline |
| `02_cloud_mask_and_coregister.py` | 2022 Grade-C cloud & solar-projected shadow mask (sparing permanent bright roofs), flat-ground sub-pixel phase correlation (`2022 -> 2021`) | done, tested offline |
| `03_resample_and_export_cutouts.py` | single-pass strip-windowed warp of native (`0p30m`, `0p55m`, `1p50m`) & `0p60m` cutouts (`1=R, 2=G, 3=B, 4=NIR`), matching `*_cloudmask.tif` grids, and post-export hold-out registration validation | done, tested offline |
| `03b_suggest_picf_roofs.py` | discover, filter (`5 m` inset, cloud-free, low-CV, IRLS temporally invariant), and spatially/albedo-stratify 25 `asphalt` + `concrete` PICF roofs (`data/vectors/picf_roofs.geojson`) + `2021 vs. 2022` visual QA contact sheet | done, tested offline |

Inputs, outputs, how to run and how to test: [INTERFACE.md](../../INTERFACE.md) (§2, §5, §8, §9.1).

> **Note for Roles 2 & 3 (RQ2):** None of the 8 Masterclass KOMPSAT-3A tiles contain valid (`DN > 0`) pixels over Parcul Grozăvești due to rotated `0`-nodata swath corners in `2019-07-07` and `2021-08-25`. In addition to the 661 Grozăvești crowns (`0.30 m` & `1.50 m`), Role 1 exported a 100%-valid **3-sensor same-park overlap over Parcul Carol I (`carol`)** (`0.30 m` Pléiades Neo, `0.55 m` KOMPSAT-3A `2021-08-25`, and `1.50 m` SPOT 7 `2021-08-20` — captured 5 days apart!) — full details in [INTERFACE.md §5.4](../../INTERFACE.md#54-dataset-audit-finding-roles-2--3-please-read--kompsat-3a-over-parcul-grozavesti).

