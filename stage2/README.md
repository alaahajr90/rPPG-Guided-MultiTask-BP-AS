# Stage 2 — Correlation-only rPPG reconstruction (selected)

The selected study preserves the supplied original Stage-2 decoder/encoder source. Although the module contains historical v3/v4 loss functions and initial coefficients, its *final configuration override* sets correlation weight = 1 and waveform, derivative, spectrum, band, standard deviation, morphology and auxiliary weights = 0 when `CAL_WAVE=0`.

- Input: 128 frames, 3×64×64 ROI, original pixel scale (not /255).
- Transfer: fold-matched Stage-1 seven-layer Conv3D encoder; frozen BatchNorm running statistics.
- Decoder: dilated Conv1D residual stack; three auxiliary heads present but unsupervised.
- Output: reconstructed rPPG `[B,128]` and separate late F7 `[B,128,64]` via `forward_late_features`.
- CV: 120 epochs maximum, patience 18, AdamW with early encoder LR 1e-5, late LR 5e-5, decoder LR 2e-4.
- Training: on Linux with original private splits/caches only; the public repo is **not** a complete runnable numerical reproduction.

Do **not** run the older `refit_final_corr.py`: the revised P4 study uses ten frozen fold checkpoints without full-development refitting.
