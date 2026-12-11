# Finer Pixels, Taller Trees — Bucharest CHMv2 Urban Audit

**Input-resolution sensitivity of CHMv2 canopy-height predictions in Bucharest: an audit of how Meta's open Canopy Height Model v2 responds to pixel spacing, viewing geometry and built surfaces, without independent height truth.**

ROSPIN Satellite Data Processing Masterclass · Scientific Research Track · Bucharest, Romania

Paper: *Finer Pixels, Taller Trees: Input-Resolution Sensitivity of CHMv2 Canopy-Height Predictions in Bucharest* — D. Coștiug, A. Csavlovics, R.-S. Tcaciuc. Source and PDF in [`paper/revised/`](paper/revised/) (`main.tex` / `main.pdf`, supplement in `supplement.tex` / `supplement.pdf`).

---

## Why this project exists

Airborne LiDAR (ALS) remains the most accurate source of urban canopy height (Dong et al., 2025), but ALS is unevenly available and episodic in time (Brandt et al., 2026). Cities without suitable ALS can instead turn to satellite-based models such as **CHMv2** (DINOv3 ViT-L backbone + DPT head, [`facebook/dinov3-vitl16-chmv2-dpt-head`](https://huggingface.co/facebook/dinov3-vitl16-chmv2-dpt-head)). CHMv2 was developed on sub-metre Maxar imagery, but as an openly released model it can be applied to imagery from other sensors and resolutions.

Dong et al. evaluated static canopy-height maps against LiDAR. We ask a different question: **how do CHMv2 predictions for the same trees change when the input resolution or viewing geometry changes?** We test this in Bucharest because that is where our multi-sensor satellite imagery was available.

**Our approach:** we audit existing CHMv2 predictions under paired input representations and acquisitions over the same Bucharest trees, with explicit raster contracts, paired sampling units and rejection criteria. There is no independent height reference, so every result is **prediction sensitivity, never accuracy or tree growth**.

## Research questions

| # | Question | Data | Comparison |
|---|----------|------|------------|
| **RQ1** – Input resolution (core) | How do paired CHMv2 crown predictions change with input pixel spacing? | Parcul Grozăvești, 661 crown polygons. Primary: Pléiades Neo, 2 Aug 2023. Secondary: SPOT 7, 20 Aug 2021 | Pléiades 0.30 m vs 0.60 m (same acquisition); SPOT 1.50 m vs cubic-upsampled 0.60 m |
| **RQ2** – Viewing geometry / repeat pass | How do predictions differ between two acquisitions with different off-nadir angles, vertically and as a horizontal pattern shift? | East Bucharest KOMPSAT-3A, 29 Jul 2021 vs 19 Jul 2022; zones E01–E07 | 14.21° vs 24.53° off-nadir on a common 0.60 m grid; PICF vs RAW8 radiometric ablation |
| **RQ3** – Built-surface controls | How do prediction exceedances on built surfaces vary with proximity to mapped vegetation? | OSM building footprints + two-date NDVI (East corridor); small optical-interior road sample | Zone 1 (>15 m from vegetation) vs Zone 2 (≤15 m) |

Parcul Carol I (Pléiades Neo, KOMPSAT-3A, SPOT 7) supplies raster-delivery checks only; it has no crown-level analysis.

> **Numbering note:** the paper reordered the research questions. Some script and figure file names still use the earlier numbering, in which resolution was RQ2 and off-nadir geometry was RQ1 (for example `13_analyze_rq1_offnadir_predictions.py` and `rq2_pleiades_regression.png`). The table above and the paper use the current numbering.

## Key findings

All differences are between CHMv2 predictions; none is an error against measured height.

- **RQ1 — finer pixels, taller predictions.** For the same 661 crowns, finer input spacing gives taller crown-median predictions on both sensors:
  - Pléiades Neo: predictions from 0.30 m inputs average **+3.577 m** above those from 0.60 m inputs (median +3.338 m; 568 of 661 crowns higher).
  - SPOT 7: predictions from upsampled 0.60 m inputs average **+2.108 m** above those from 1.50 m inputs (median +1.831 m; 543 of 661 crowns higher), although upsampling adds no observed detail.
  - Regressing fine-grid on coarse-grid predictions gives slopes of **1.541** (Pléiades) and **1.633** (SPOT). This is consistent with a multiplicative *apparent-scale* effect: crowns spanning more pixels may look like larger, taller trees. The mechanism is a hypothesis, not a demonstrated cause.
  - The direction holds in all four crown-area groups.
  - **Implication:** do not compare or merge CHMv2 outputs from different GSDs without matching input resolution. No single additive correction is justified.
- **RQ2 — repeat pass.** 2022-minus-2021 mean differences are positive in all seven East zones (+0.391 to +4.088 m in E01–E05, PICF). They cannot be separated from the nearly one-year interval and radiometric differences. No horizontal displacement passes the primary correlation gates, and that outcome depends on the competitor radius.
- **RQ3 — built surfaces.** At NDVI 0.20, prediction exceedance above 2 m is 8.67–9.61% on buildings within 15 m of mapped vegetation, versus 0/180414 pixels beyond 15 m.

## Key methods

- **Paired crown comparison (RQ1):** the crown-median prediction on each grid, reported as finer minus coarser (Δ = H_fine − H_coarse). Summaries include means, medians, sign counts, descriptive OLS / Theil–Sen / total-least-squares fits, and crown-area quartile groups. Block-resampling sensitivity is in the supplement.
- **Repeat-pass differences (RQ2):** per-pixel 2022 − 2021 differences on common-valid support, with a PICF vs RAW8 radiometric ablation and an NDVI-only robustness screen. Horizontal shifts are tested by masked cross-correlation with support, peak, peak-to-sidelobe and competitor-margin gates. A theoretical relief calculation (Δd = h · tan θ_inc) gives geometric context only and is not applied as a correction.
- **Built-surface controls (RQ3):** footprints defined without using predicted heights, split by distance to NDVI vegetation into Zone 1 and Zone 2. The exceedance rates are operational. They are not verified false positives.
- **Pre-processing:** cloud and cloud-shadow masking, ground-only co-registration, PICF (pseudo-invariant roof) radiometric matching, cubic resampling to 0.60 m.
- **Inference:** zero-shot CHMv2 on fixed 512 × 512-pixel chips. The paper analyzes the delivered prediction rasters without rerunning inference. The defaults in `05_chmv2_sliding_inference.py` (50% overlap, Hann blending, fp16) describe the pipeline script; the exact model/processor revision used for the delivered rasters is not recovered.

## Repository structure

```
bucharest-chmv2-audit/
├── config/
│   └── paths_and_constants.yaml   # Shared CRS (EPSG:32635), AOIs, 15 m buffer, 512 px chips
├── data/                          # NOT committed (see .gitignore). Only the READMEs are tracked.
│   ├── raw/                       # Original Masterclass tiles + _Aux.xml / .DIM metadata
│   ├── processed/                 # Co-registered, cloud-masked, resampled GeoTIFFs   (Role 1)
│   ├── predictions/               # CHMv2 height rasters, float32 metres              (Role 2)
│   └── vectors/                   # OSM buildings/roads, Zone 1/2 masks, park crowns  (Role 3)
├── src/
│   ├── role1_geospatial/          # 01–03b: metadata & overlap, cloud mask & co-registration, resampling, PICF roofs
│   ├── role2_modeling/            # 04–06: PICF matching, CHMv2 inference, static WRI map + swipe_demo/
│   └── role3_audit/               # 07–14 + publication/: controls, scoring, RQ analyses, paper tables & figures
├── figures/                       # 300 DPI figures for the paper
├── paper/
│   ├── revised/                   # Current manuscript ("Finer Pixels, Taller Trees") + supplement + CHANGELOG
│   └── ...                        # Previous version ("Same Trees, Different Look"), kept for reference
├── INTERFACE.md                   # data contract between the roles (formats, names, I/O)
├── requirements.txt
└── README.md
```

**Data contract:** every raster and vector layer uses **EPSG:32635** (WGS 84 / UTM 35N). All file formats, names and the inputs/outputs of each script are defined in **[INTERFACE.md](INTERFACE.md)**.

## Pipeline

| Step | Script | Paper RQ | Owner |
|------|--------|----------|-------|
| 01 | `01_parse_metadata_and_overlap.py` – read off-nadir & ground incidence angles, azimuths, sun elevation; build overlap AOIs | RQ2 | Role 1 |
| 02 | `02_cloud_mask_and_coregister.py` – cloud/shadow mask, ground-only co-registration | RQ2 | Role 1 |
| 03 | `03_resample_and_export_cutouts.py` – native and 0.60 m cutouts | RQ1, RQ2 | Role 1 |
| 03b | `03b_suggest_picf_roofs.py` – candidate pseudo-invariant roofs | RQ2 | Role 1 |
| 04 | `04_picf_radiometric_match.py` – PICF histogram/moment matching | RQ2 | Role 2 |
| 05 | `05_chmv2_sliding_inference.py` – zero-shot CHMv2 inference | all | Role 2 |
| 06 | `06_fetch_static_wri_chmv2.py` – clip the published Meta/WRI CHMv2 map | RQ1, RQ2 | Role 2 |
| 07 | `07_build_stratified_controls.py` – OSM footprints, NDVI, Zone 1 / Zone 2 | RQ3 | Role 3 |
| 08 | `08_score_crowns_and_controls.py` – crown and control metrics | RQ1, RQ3 | Role 3 |
| 09 | `09_generate_paper_figures.py` – paper figures | all | Role 3 |
| 10 | `10_measure_offnadir_displacement.py`, `10_audit_offnadir_effects.py` – horizontal diagnostics | RQ2 | Role 3 |
| 11 | `11_analyze_resolution_sensitivity.py` – paired crown resolution comparison | RQ1 | Role 3 |
| 12 | `12_audit_rq2_delivery.py` – resolution-product delivery checks *(file name uses old numbering)* | RQ1 | Role 3 |
| 13 | `13_analyze_rq1_offnadir_predictions.py` – repeat-pass vertical differences *(file name uses old numbering)* | RQ2 | Role 3 |
| 14 | `14_analyze_rq3_negative_controls.py` – built-surface controls | RQ3 | Role 3 |
| — | `role3_audit/publication/` – NDVI robustness, point-review analysis, road interiors, table reruns | RQ1–RQ3 | Role 3 |

## Building the paper

```bash
cd paper/revised
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
pdflatex supplement.tex && bibtex supplement && pdflatex supplement.tex && pdflatex supplement.tex
```

## Setup

Requirements: Python 3.10+, an NVIDIA GPU with 8–12 GB VRAM (or Google Colab), 16 GB+ RAM.

```bash
git clone https://github.com/CsavlovicsAlex/bucharest-chmv2-audit.git
cd bucharest-chmv2-audit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# CHMv2 is a gated model: accept the licence on Hugging Face first, then
huggingface-cli login
```

Put the Masterclass imagery in `data/raw/` and set paths in `config/paths_and_constants.yaml`.

## Limitations

These are stated once, in full, in the paper's Limitations section:

- There is no independent height truth, so no result ranks the products by accuracy.
- RQ1 uses one park with spatially dependent crowns.
- RQ2 confounds viewing geometry with date, azimuth and radiometry.
- RQ3 controls are not independently verified as zero-canopy or stable surfaces.

## Data & licensing

- **Commercial VHR imagery (KOMPSAT-3A, Pléiades Neo, SPOT 7) is provided under the Masterclass licence and must never be committed.** `.gitignore` excludes everything under `data/` plus common raster/metadata formats anywhere in the repo. Run `git status` before every push.
- Derived prediction rasters and original vectors are not redistributed either. All reported results are contained in the paper and its supplement.
- Open data used: OpenStreetMap (© OpenStreetMap contributors, ODbL), Meta/WRI static CHMv2 (AWS Open Data). `07_build_stratified_controls.py` also accepts Global Building Atlas footprints, but the paper's controls use OSM only.
- CHMv2 weights are subject to Meta's licence on Hugging Face.

## Deliverables (due 11 December 2026)

1. Scientific research paper, IEEE conference format (`paper/revised/`)
2. This reproducible Python repository
3. Presentation and 2-minute demo video (14.2° vs. 24.5° swipe map)

## Key references

Cited in the paper:

- Brandt, J., Yi, S., Tolan, J., et al. (2026). *CHMv2: Improvements in Global Canopy Height Mapping using DINOv3.* [arXiv:2603.06382](https://arxiv.org/abs/2603.06382)
- Dong, H., Xu, Z., Wu, J., Lan, T., Wang, L., Shao, G., Tang, L. (2025). High-precision airborne LiDAR remains essential for urban forestry: Revealing the limitations of recent large-scale canopy height products in urban contexts. *Int. J. Appl. Earth Obs. Geoinf.*, 143, 104791. [doi:10.1016/j.jag.2025.104791](https://doi.org/10.1016/j.jag.2025.104791)
- Tolan, J., et al. (2024). Very high resolution canopy height maps from RGB imagery using self-supervised vision transformer and convolutional decoder trained on aerial lidar. *Remote Sensing of Environment*, 300, 113888. [doi:10.1016/j.rse.2023.113888](https://doi.org/10.1016/j.rse.2023.113888)
- Siméoni, O., et al. (2025). *DINOv3.* [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)
- Woodcock, C. E., Strahler, A. H. (1987). The factor of scale in remote sensing. *Remote Sensing of Environment*, 21(3), 311–332. [doi:10.1016/0034-4257(87)90015-0](https://doi.org/10.1016/0034-4257(87)90015-0)
- Gurjar, S. B., Padmanabhan, N. (2005). Study of various resampling techniques for high-resolution remote sensing imagery. *J. Indian Soc. Remote Sens.*, 33(1), 113–120. [doi:10.1007/bf02989999](https://doi.org/10.1007/bf02989999)
- Erker, T., et al. (2019). A statewide urban tree canopy mapping method. *Remote Sensing of Environment*, 229, 148–158. [doi:10.1016/j.rse.2019.03.037](https://doi.org/10.1016/j.rse.2019.03.037)
- Bland, J. M., Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*, 327(8476), 307–310. [doi:10.1016/s0140-6736(86)90837-8](https://doi.org/10.1016/s0140-6736(86)90837-8)
- Fraser, C. S., Hanley, H. B. (2005). Bias-compensated RPCs for sensor orientation of high-resolution satellite imagery. *Photogramm. Eng. Remote Sens.*, 71(8), 909–915 (supplement). [doi:10.14358/pers.71.8.909](https://doi.org/10.14358/pers.71.8.909)

Further background (not cited in the paper):

- Fogel, F., et al. (2025). Open-Canopy: Towards Very High Resolution Forest Monitoring. *CVPR 2025.* [arXiv:2407.09392](https://arxiv.org/abs/2407.09392)
- Moudrý, V., et al. (2026). Spaceborne Canopy Height Products Should Be Complemented With Airborne Laser Scanning Data. *Earth and Space Science*, 13(1). [doi:10.1029/2025EA004544](https://doi.org/10.1029/2025EA004544)
