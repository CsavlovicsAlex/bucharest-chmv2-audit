# PR #5 follow-up corrections

These local changes address the three correctness findings submitted on 11 December 2026 against `c187faa`. They do not rewrite saved scientific outputs or revise the paper. No review thread was resolved and no GitHub content changed.

## Cloud masks across multiple prediction grids

`08_score_crowns_and_controls.py` accepts repeatable assignments:

```bash
python src/role3_audit/08_score_crowns_and_controls.py \
  --crowns data/vectors/grozavesti_crowns.geojson \
  --predictions /path/to/first_chmv2.tif /path/to/second_chmv2.tif \
  --prediction-cloud-mask first_chmv2=/path/to/first_mask.tif \
  --prediction-cloud-mask second_chmv2=/path/to/second_mask.tif \
  --output-dir /path/to/new_scoring_directory
```

The key is the prediction filename stem. Explicit masks require exact CRS, affine transform, width/height, one band and binary 0=clear/1=exclude values. Unknown/duplicate assignments, missing files and explicit grid mismatches fail before feature output is written. Per-prediction assignments override a legacy shared `--cloud-mask`. Assignments cannot be combined with `--cloud-mask-already-applied`.

For backward compatibility, a shared mask is applied only to identical grids. Other predictions are scored without that supplied mask, with a warning and a `shared_mask_skipped_grid_mismatch` record. This does **not** establish that unmasked predictions are cloud-free. Grid identity alone does not establish scene/date identity, so per-prediction assignments are preferred when scene coverage or dates differ. `run_provenance.json` now includes `cloud_masks_by_prediction` with the actual applied path and selection/skip reason for each prediction. The old `cloud_mask_path` field retains the supplied shared argument for compatibility; it is not evidence that every prediction received it.

## Optional coregistration fit

`10_audit_offnadir_effects.py` reads the default `coregistration_east.json` only when it exists. Missing optional fits produce JSON `null` for `ground_offset_and_transform` and `inputs.coregistration`; scene metadata and independent registration validation remain required. An explicitly supplied missing fit still fails rather than concealing a path error. Available default fits are still consumed and their actual path is recorded.

## Full-search competing peaks

`13_analyze_rq1_offnadir_predictions.py` now finds the best finite competing correlation across the **whole coarse search surface**, excluding the coarse winning cell and its eight immediate neighbours, matching the PSR sidelobe exclusion. The numerator remains the refined native-grid peak. The margin is therefore refined peak minus best eligible coarse correlation. This is a coarse-search diagnostic, not an exhaustive native-grid competing-peak search or a physical displacement measurement.

Unlike the former local fine-candidate lookup, a 3×3 local refinement no longer implies an empty competitor set. Distant repeated peaks are tested even if they are outside the local refinement. With truly no finite competing coarse cell, the margin remains undefined and the candidate remains unsuitable with explicit missing-competitor diagnostics. Existing peak ≥0.20, PSR ≥3, margin ≥0.10, support and boundary gates are unchanged.

The existing `peak_minus_best_nonadjacent` CSV field is retained, with new fields `ambiguity_competitor_scope`, `ambiguity_competitor_count`, `best_competing_coarse_correlation`, `ambiguity_exclusion_halfwidth_px` and `local_refinement_halfwidth_px` that make the changed definition explicit. The exclusion is a square in coarse cells, with halfwidth `coarse_surface_pixel_stride` in native prediction pixels; its physical scale varies with stride/GSD. A numeric gate pass still requires independent imagery/vegetation review. New generated methods describe the definition and warn against applying it retrospectively to historical outputs.

## Earlier review

The nine earlier comments were also inspected. Their fixes are already present at the current PR head: namespaced source IDs, multiple control inputs, configured vector directory, dictionary lookup, fail-closed vegetation loss, repaired coverage, empty statistics handling, per-prediction control plots and indexed vegetation distances. In particular the still-current line annotation about dropped vegetation precedes the existing `vegetation_loss`/`coverage_loss` downgrade; its regression tests verify that no Zone 1 controls survive those cases.

## Validation

`tests/test_pr5_followup.py` adds synthetic regressions for multi-grid default discovery, real mask application and per-prediction provenance; mapping overrides and errors; missing/present default coregistration and explicit missing paths; the reported 110×120 sharp centred peak; full-surface distant competitors; empty competitor sets; and periodic ambiguity at all three coarse strides. Existing scoring/RQ1 tests and the full Role 3 suite are also run. These fixtures test software behaviour only and are not Bucharest evidence.

No shared configuration, dependencies, root documentation, saved rasters/vectors, paper or original analysis output is modified. The new options and changed method are documented here without editing the shared `INTERFACE.md` in this task.

Validation results: full Role 3 suite **112 passed, 10 subtests passed**. The final focused follow-up suite was rerun after tightening the empty-competitor reason assertion. In-memory compilation of all Role 3 scripts/tests and `git diff --check` passed.

```bash
MPLCONFIGDIR=/tmp/role3-pr5-mpl OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /home/seraph/venvs/chmv2/bin/python -m pytest -q -p no:cacheprovider src/role3_audit/tests
```
