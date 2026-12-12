# Stage 3 — P4 paired multi-task vascular estimation (selected)

The active source in `stage3/` was copied unchanged from **`stage3_paired_study/`** inside the supplied December revision ZIP, *not* from `stage3/` (E0) or `stage3_E0_backup_*`.

Effective configuration requires `CAL_RUN_ROOT`, `STAGE3_PAIRED_OUTPUT`, `STAGE3_PAIR_ALPHA=1.0`. The last overrides define the selected P4 loss:

- `V11_MAE_WEIGHT=1.0`, `V11_RMSE_WEIGHT=0`, `V11_CCC_WEIGHT=0`, `V11_VARIANCE_WEIGHT=0`.
- `V11_SBP_WEIGHT=V11_DBP_WEIGHT=V11_STIFFNESS_WEIGHT=1/3`.
- `V14_PAIR_WEIGHT=1.0`, paired Huber beta 0.5.
- Matching D03 residual correction for paired SBP with detached base difference; DBP and stiffness retain 0.45/0.40/0.15 pair-comparison coefficients.
- CV maximum 180 epochs, early-stop patience 28, learning rate 1.5e-4, weight decay 2e-4, batch 8.
- Held-out: average *ten frozen fold-matched* Stage2/Stage3 predictions in native units after fold-specific inverse target scaling. **No full-development refit**.

`test_P4_ensemble.py` is a transparent historical **held-out evaluation script**, not an automated test. Do not execute it without separately authorized access to the original private dataset and checkpoints, and do not recompute the already-used held-out cohort as an exploratory activity.
