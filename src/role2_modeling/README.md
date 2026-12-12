# Role 2 — Foundation Model (CHMv2) & ML / Demo

| Script | What it does | Status |
|--------|--------------|--------|
| `04_picf_radiometric_match.py` | PICF roof moment/histogram matching of the East pair, one shared uint8 stretch (`_picf` + `_raw8` for the ablation), leave-one-roof-out check | done, tested offline |
| `05_chmv2_sliding_inference.py` | zero-shot CHMv2, 512 px chips, 50 % overlap, Hann blending | done, tested offline |
| `06_fetch_static_wri_chmv2.py` | clip the published Meta/WRI CHMv2 map from AWS Open Data | done, tested offline |
| `swipe_demo/` | 14.2° vs. 24.5° swipe map for the demo video | done; the video is recorded separately |

Inputs, outputs, how to run and how to test: [INTERFACE.md](../../INTERFACE.md) (§6, §7, §10).
