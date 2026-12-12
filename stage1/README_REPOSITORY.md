# Stage 1 — self-supervised facial video representation

The Stage-1 Python source is preserved unchanged in the rPPG-VascNet update. Its seven Conv3D layers produce `[B,128,64]` temporal encoder features from `[B,3,128,64,64]` RGB ROI clips.

The selected revised P4 study uses **fold-matched** Stage-1 encoder checkpoints to initialize Stage-2 fold models. A historical full-development Stage-1 encoder is documented in `README_STAGE1_FINAL.md`, but it is **not** evidence that P4 used full-development Stage-2/Stage-3 refits. P4 held-out evaluation used ten frozen fold pipelines.

Never regenerate the original 540/60 subject split or reuse held-out outcomes for training. Historical Linux paths and QC source hashes remain in the scientific code.
