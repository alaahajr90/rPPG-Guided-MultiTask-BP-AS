# Manuscript-to-code alignment — revised rPPG-VascNet (11 December 2026)

| Manuscript | Selected implementation | Evidence/qualification |
|---|---|---|
| Title, abstract; Sections 3.1–3.3 | `stage1/` | Seven-layer Conv3D encoder; selected Stage-1 source not changed in this patch |
| Section 3.4; Eq. (7) | `stage2/config_stage2.py`, `stage2/losses_stage2.py` | `CAL_WAVE=0`; final config overrides set corr weight 1 and other losses/aux 0 |
| Section 3.5 | `stage3/model_stage3.py`, `stage3/data_stage3.py` | Waveform, F7, amplitude descriptors, camera-aware pooling |
| Section 3.6; Eqs. (12)–(18) | `stage3/losses_stage3.py`, `stage3/paired_loss_v20.py`, `stage3/config_stage3.py` | MAE-only absolute targets, equal weights, paired alpha 1, Huber β=0.5, D03 correction |
| Sections 4.3–4.5 | `stage1/split_protocol.py`, `stage2/train_stage2_cv.py`, `stage3/train_stage3_cv.py` | Same 540/60 subject split, ten fold-matched upstream/downstream paths. Private split files are not published. |
| Sections 3.7, 4.5, 5.6 | `stage3/test_P4_ensemble.py` | Equal-weight ensemble of ten frozen fold checkpoint pairs; inverse scale before averaging. This file also contains label-based evaluation; never execute as a CI test. |

## Effective settings and historical overrides

The preserved `stage2/config_stage2.py` begins with old v3/v4 definitions. Those values are **overridden at module end** when `CAL_RUN_ROOT` is set and `CAL_WAVE=0`. The final settings, not the earlier definitions, are the selected scientific configuration.

The `stage3/config_stage3.py` file contains historical v11/v20 defaults followed by an E0 calibration override and then the final paired-study override. With `CAL_RUN_ROOT`, `STAGE3_PAIRED_OUTPUT`, and `STAGE3_PAIR_ALPHA=1.0`, its **effective** P4 parameters are absolute MAE weight 1.0, RMSE/CCC/variance weights 0, all three task weights 1/3, and overall paired weight 1.0. The P4 CV trainer applies paired loss only for valid pairs.

The original shared Stage-2 model has late feature extraction via `forward_late_features()`. The test script uses `model.decoder(f7)` and does not require retraining Stage 2. All ten ensembles use frozen model weights and fold-specific scalers.

## Evaluation interpretation

- MCD-rPPG: 600 persons, 540 development, 60 fixed held-out; two before/after states, three cameras; subject-exclusive folds.
- Stage-2 fold-mean Pearson r: **0.6489 ± 0.0284**.
- Development pooled OOF MAE: **11.8680 / 6.9319 / 1.9952** (SBP / DBP / stiffness).
- P4 held-out MAE: **10.5972 / 6.9318 / 1.9076**.
- These figures were *transcribed from the revised manuscript*, not independently reproduced from the ZIP.
- The same held-out cohort was previously evaluated under A2; the new P4 evaluation is not a first-ever blind assessment. Stage-3 P4 selection used development CV.
- Stiffness is reported on its dataset-native numerical scale; do not equate it with PWV or infer a physical unit.

## Open reproducibility boundaries

The source ZIP omits training-derived checkpoint tensors, split manifests, labels and HDF5 clips. Without the original run contracts and ten paired checkpoint files, an external user cannot perform checkpoint-level numerical reproduction. Historical Linux paths must be mapped explicitly by the researcher; **do not** rewrite source code and then claim byte-for-byte identity to training. The P4 code ZIP also contains superseded E0 backups and multi-megabyte logs; these are intentionally excluded from public source.

No training, checkpoint loading, or held-out testing was executed while preparing this release.
