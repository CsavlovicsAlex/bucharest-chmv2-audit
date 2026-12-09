# Role 3 — Spatial Audit and Scientific Outputs

Role 3 turns validated vector references and CHMv2 prediction rasters into stratified controls, descriptive prediction summaries, and figures. The scripts do not acquire data, alter Role 2 predictions, or establish absolute canopy-height accuracy.

## Environment and dependencies

Use Python 3.10 or newer. Install the repository dependencies from the root `requirements.txt`. Role 3 uses GeoPandas, Shapely, PyProj, PyYAML, Rasterio, NumPy, pandas, and Matplotlib; pandas is also required by GeoPandas. The test suite uses pytest. No network download is performed by these scripts.

Run scripts from any working directory; their default config and output paths resolve from the repository root. Supply data paths explicitly when they differ from the documented defaults.

## Script 07 — build stratified controls

`07_build_stratified_controls.py` validates and repairs building, road-surface, vegetation, and vegetation-coverage vectors; reprojects them to the configured metric CRS; measures polygon-to-vegetation distance; and writes source-specific inputs plus combined control strata.

```bash
python src/role3_audit/07_build_stratified_controls.py --help
python src/role3_audit/07_build_stratified_controls.py \
  --buildings osm=buildings_osm.geojson \
  --buildings gba=buildings_gba.geojson \
  --roads osm=road_surfaces.geojson \
  --vegetation vegetation_reference.geojson \
  --vegetation-coverage vegetation_coverage.geojson \
  --coverage-complete --id-field inspected_id
```

Relative vector inputs resolve under `--vectors-dir` (default: repository `vectors/`) or `ROLE3_VECTORS_DIR`. `--processed-dir` / `ROLE3_PROCESSED_DIR` are available for raster inputs. Repeat `--buildings SOURCE=PATH` or `--roads SOURCE=PATH` for multiple files. Source labels are required lowercase filename-safe slugs of at most 48 characters: a leading letter followed by letters, digits, `_` or `-`. Repeated files with the same label are combined in sorted path order. Duplicate source feature IDs are rejected rather than silently overwritten.

Road inputs must be polygonal road surfaces. Road centrelines are not buffered because the project has no approved road width. Source-specific outputs are named `<source>_buildings_east.geojson` and `<source>_roads_east.geojson`; an OSM and GBA input therefore produce separate `osm_...` and `gba_...` files. Every source-specific feature has matching `source` and `source_labels` values; the latter is a comma-delimited list. Feature properties preserve source fields and `source_id`; exact duplicate surfaces retain their source IDs and attributes in `duplicate_source_provenance` (a JSON array property in GeoJSON).

Combined outputs are `zone1_pure_builtup.geojson`, `zone2_canopy_spillover.geojson`, `unknown_controls.geojson`, and `unknown_and_excluded_controls.csv`. Zone 1 is strictly greater than 15 m; Zone 2 includes distances from 0 through exactly 15 m. The combined GeoJSON properties include `source`, `source_labels`, `source_id`, `type`, `zone`, `distance_m`, `coverage_status`, geometry-repair diagnostics, and duplicate-source provenance when applicable.

Without an explicit `--coverage-complete` assertion and a coverage polygon, potentially classifiable features remain `unknown`. A coverage polygon must cover each feature plus the configured 15 m neighborhood. An empty vegetation reference remains `unverified` and produces UNKNOWN features even if the flag is supplied. An incomplete vegetation reference does not imply infinite distance or prove a vegetation-free surface. The flag records an operator assertion; it does not independently establish mask completeness.

## Script 08 — score crowns and controls

`08_score_crowns_and_controls.py` checks prediction raster metadata and grid alignment, summarizes valid pixels over crown and control polygons, pairs crown predictions, and aggregates threshold exceedance by control zone.

```bash
python src/role3_audit/08_score_crowns_and_controls.py --help
python src/role3_audit/08_score_crowns_and_controls.py \
  --crowns vectors/grozavesti_crowns.geojson \
  --controls vectors/role3/unknown_controls.geojson \
  --predictions data/predictions/scene_chmv2.tif \
  --output-dir scoring-output
```

Crown vectors require a unique `crown_id`. Controls require `source_id`, `coverage_status`, and a `zone` field. Only `zone1` and `zone2` controls with verified coverage are eligible; UNKNOWN or unsupported zones are retained in feature outputs with an exclusion reason and are not included in zone summaries. Predictions must be one-band float32 GeoTIFFs with `canopy_height_m` band description, metre units, NoData `-9999`, and the configured CRS. All-NoData predictions fail. A cloud mask must exactly match the prediction grid; values are `1=exclude`, `0=clear`. Valid zero predictions remain valid. Outputs are `all_feature_statistics.csv`, `paired_crown_disagreement.csv`, `control_threshold_summary.csv`, per-layer feature CSVs, and `run_provenance.json`. The all-feature table records IDs, prediction metadata, geometry and exclusion status, total/in-raster/valid pixel counts, valid fraction, mean/median/standard deviation/P95/maximum, and fractions exceeding each configured threshold. The paired table records prediction pair identifiers, crown count and coverage, each crown median, their mean, and signed difference (`prediction_b - prediction_a`). The control table records prediction, zone, eligible feature and valid pixel counts, and threshold exceedance by zone. Zone 1 and Zone 2 remain separate.

## Script 09 — generate figures

`09_generate_paper_figures.py` creates figures only from Script 08 scoring tables. It supports crown prediction distributions, paired prediction differences, Bland–Altman agreement plots, and eligible control-zone comparisons. Missing or empty tables produce a methods note and figure index without placeholder scientific plots.

```bash
python src/role3_audit/09_generate_paper_figures.py --help
python src/role3_audit/09_generate_paper_figures.py \
  --input-dir scoring-output --output-dir figures/role3
```

The output index `figure_index.csv` records the generated filename, purpose, input tables, sample counts, method, and limitations. `scientific_methods_and_limitations.md` records support and interpretation limits. Figures are generated at run time and are not source inputs to the scoring pipeline.

## Scientific interpretation

Pairwise differences and Bland–Altman summaries describe agreement or disagreement between predictions over shared sampling geometries. They are not absolute error or accuracy metrics. Absolute height accuracy requires independent canopy-height reference measurements. Crown polygons alone provide geometry, not height ground truth.

Zone 1 is an operational negative-control stratum conditional on vegetation-reference completeness, registration, dates, and crown overhang. Zone 2 is a canopy-spillover/edge context and is not pure negative ground truth. A prediction over a control surface is not by itself an independent measurement of tree height.

Real CHMv2 predictions must pass numerical and metadata validation before scoring. The initial real GPU pilot produced invalid values; Role 2 Script 05 diagnosis remains separate work. Software tests do not validate real predictions or establish scientific findings.

## Tests

Run the Role 3 tests and the synthetic 07 → 08 → 09 integration test with:

```bash
python -m pytest -q src/role3_audit/tests
```

Run relevant offline Role 2 regression tests with:

```bash
python -m pytest -q src/role2_modeling/tests
```

The optional real-model Script 05 smoke test is skipped unless explicitly enabled and requires an already available gated checkpoint. Synthetic test outputs are software fixtures, not Bucharest results.
