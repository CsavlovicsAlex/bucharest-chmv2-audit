# Revision change log

Build: same as BUILD.md, run for `main.tex` and then `supplement.tex` (both use `references.bib`).
Result: main article 7 pages including references (was 9); supplement 3 pages. Abstract 249 words.

## Number handling
No number was recomputed or re-rounded. The only change is a sign flip where RQ1 is now written as finer minus coarser:
- Pléiades mean −3.577 → +3.577 (median −3.338 → +3.338); "568 decreases" → "568 higher at 0.30 m".
- Pléiades area-group means −3.199/−3.206/−4.197/−3.710 → +3.199/+3.206/+4.197/+3.710.
- Pléiades block-resampling endpoints −4.905…−2.454 → +2.454…+4.905. The old values are still given in the supplement.
- SPOT values were already finer minus coarser, so they are unchanged.

Rounded values (3.58, 1.54, 8.7–9.6 %, 14.2°, and so on) appear only in the abstract text you supplied.

## Files and sections
- **main.tex**: new title and PDF metadata.
- **abstract.tex**: replaced with your text. To reach ≤250 words I made small trims: "under paired input representations", "Secondarily", "existing", "therefore" and "prediction" were dropped, and "which cannot be separated from … radiometric differences" became "confounded with the one-year interval and radiometry". A LaTeX comment flags the Pléiades intercept (see markers). Keywords now include "input resolution".
- **introduction.tex**: added a new first paragraph on LiDAR vs. satellite motivation (Dong et al., the CHMv2 note on uneven ALS, the gap statement) using the wording you specified. The old two paragraphs are merged into one. RQs are reordered (RQ1 resolution, RQ2 repeat pass, RQ3 built surfaces), and the Dong et al. false-positive point is added to RQ3.
- **data.tex**: now has Grozăvești first, then East, then model, then Carol. The E-zone selection detail moved to Supplement S1 and the Carol detail to S4. Added the placeholder map figure (Fig. 1). Table I has a new RQ column and its rows are reordered.
- **methods.tex**: reordered to validation → RQ1 → RQ2 → RQ3, with the bounds swapped to match the new RQ numbers. The RQ1 difference is redefined as Δ = H_fine − H_coarse, with a sign-convention note relating it to the figure axes, and the text states which fit is "fine on coarse" for each sensor. The horizontal-diagnostic details, screen mask, point audit and relief equation are cut to 3 sentences here, with the full text in Supplement S2. The block-resampling method moved to S3. "Human-checked AI optical review" is now mentioned only once, in III-D.
- **results.tex**: RQ1 comes first and is written as finer minus coarser, adding the fine-on-coarse slopes 1.541 and 1.633 while keeping all other slopes. Figure captions get RQ labels and sign-convention notes. RQ2 vertical results are unchanged in content. Horizontal displacement is now one paragraph, with Tables III–IV, the gate sweep, the G01/G05 history and the relief numbers moved to S2. Support filtering, weighting, block resampling and spatial correlation moved to S3, and Carol to S4. In-text caveats were removed. The East table is now single-column (`tables/rq2_east.tex`, same numbers, header "Pixels").
- **discussion.tex**: V-A is rewritten around "finer GSD → taller predictions" and the apparent-scale hypothesis. The old texture-cue idea is kept as an alternative, and the claim that "no additive correction" is justified now rests on slopes >1, slopes differing by sensor and fit direction, different sensors and dates, and no reference truth. V-B (geometry) is shortened. V-C Limitations now holds every caveat once, grouped by RQ, and includes the roof-control TODO sentence.
- **conclusions.tex**: now opens with the resolution finding, and the hedges are removed. Code-availability statement now mentions the supplement.
- **supplement.tex (new)**: S1 East zone selection; S2 horizontal diagnostics (with Tables S1–S2, previously III–IV); S3 RQ1 extra sensitivity; S4 Carol I. All moved text is kept verbatim except for the RQ renumbering and "visual review".
- **references.bib**: added `dong2025`.
- Not deleted: the previous version (*Same Trees, Different Look*) was removed from `paper/` after this revision was adopted, but it remains in git history (commit `af984d1` and earlier).

## Markers (all resolved)
1. [CITE?] "costly" ALS claim: removed.
2. [VERIFY] Bucharest ALS claim: removed; Bucharest is now justified by data availability.
3. [VERIFY against paper] Dong et al. false positives on built surfaces: sentence removed from the RQ3 description.
4. [VERIFY] 1.541 slope direction: confirmed from `src/role3_audit/publication/rerun_tables.py` (`ols_x_on_y_slope` regresses the 0.30 m prediction on the 0.60 m one).
5. "Small intercepts": the Pléiades fine-on-coarse intercept is 0.688 m (SPOT 0.814 m). It was recomputed from the repo's prediction rasters and crown polygons; that recomputation reproduced every published RQ1 number (means, medians, sign counts, OLS 0.554/0.399, R² 0.854, reverse slope 1.541, SPOT 1.633/0.814, R² 0.637, support medians). It is now reported in Results.
6. Dong et al. bibliography: full author names from dblp; DOI added (it resolves to the journal's article 104791).
7. "Meta's earlier map" clause: removed.
8. [FIGURE TODO]: resolved (study-area map).
9. [TODO: run analysis]: reworded as future work.
