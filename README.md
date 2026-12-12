# rPPG-VascNet: Multi-Task Learning for Blood Pressure and Arterial Stiffness Estimation

**Status:** Public research source release aligned to the revised **P4** study (11 December 2026). Source release does **not** include participant data, frozen split manifests, checkpoints, or a turnkey numerical reproduction package.

This repository implements a three-stage video-based method for estimating systolic BP (SBP), diastolic BP (DBP) and the dataset-native arterial-stiffness target. The arterial-stiffness variable is **not** claimed to be an independently verified pulse-wave-velocity measurement. External or clinical validation has not been established.

## Selected research implementation

| Folder | Active method | Experimental protocol |
|---|---|---|
| `preprocessing/` | Original Data_QC_v2 and ROI-clip extraction | 128 RGB frames, 64 × 64 ROI, **no** /255 scaling |
| `stage1/` | Self-supervised seven-layer Conv3D temporal encoder | 10 subject-exclusive folds; original source unchanged in this update |
| `stage2/` | Frozen Stage-1 initialization; Conv3D/Conv1D pulse decoder; F7 late features | **Correlation-only** objective `1 − Pearson r`, coefficient 1; zero other and auxiliary weights |
| `stage3/` | P4 camera-aware multi-task vascular regression with D03 matched-state SBP correction | Mean of three normalized-target MAEs + paired loss (weight **1.0**), 10 fold-matched models |
| `tests/` | Data-free source and synthetic behavior checks | No subject or medical data required |
| `provenance/` | Source ZIP and per-file SHA-256 identifiers | Code fingerprinting, not checkpoint authentication |
| `docs/` | Manuscript correspondence and disclosure | Selected P4 protocol and limitations |

## Important change from the earlier A2 / morphology-preserving release

- **Stage 2:** The source retains historical component functions and old v3/v4 comments, but the *effective final overrides* in `stage2/config_stage2.py` with `CAL_WAVE=0` set `W_CORR=1` and all other waveform/morphology/auxiliary loss weights to zero. This matches the revised manuscript's correlation-only Stage 2. Do not interpret the earlier assignments as active settings.
- **Stage 3:** The active code is **`stage3_paired_study/` from the supplied revision archive**, selected experiment **P4** (`STAGE3_PAIR_ALPHA=1.0`). `stage3/` and `stage3_E0_backup_*` in that archive are the **E0 MAE-only** comparison, not P4.
- **Held-out protocol:** The revised P4 model uses the *ten frozen fold-specific* Stage-2/Stage-3 checkpoint pairs and their fold-specific scalers, with equal averaging in the native target scales; **no full-development refit**. The 60-subject cohort was previously tested under A2, so this is a held-out *re-evaluation of revised P4*, **not** a first-ever blind test.
- **Model selection:** Based on development CV, including the weighted BP error and final corrected paired-SBP change score. Stage 2 max 120/patience 18; Stage 3 max 180/patience 28.

## Development and held-out results (reported in revised manuscript)

| Metric | Development OOF MAE | Revised P4 held-out MAE |
|---|---:|---:|
| SBP (mmHg) | 11.8680 | 10.5972 |
| DBP (mmHg) | 6.9319 | 6.9318 |
| Arterial stiffness (dataset-native scale) | 1.9952 | 1.9076 |

Stage-2 development fold-average Pearson correlation: `0.6489 ± 0.0284`.
These values are **manuscript-reported**, not re-computed by this source update or CI.

## Safe checks (MacBook or Linux, no training)

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs synthetic CPU source checks only. It does not train models, regenerate reference data, load checkpoints, or validate the numerical results above. Some historical Linux source files use absolute paths and depend on private local folds/checkpoints; follow [protocol documentation](docs/MANUSCRIPT_P4_ALIGNMENT.md) before any local research reproduction.

## Reproduction and execution boundaries

The historical training scripts require the original local MCD-rPPG data and a matching Linux/PyTorch/CUDA environment. For explicitly authorized **development-only** runs on Linux, the supplied source archive used `CAL_RUN_ROOT=runs/corr_mae`, `CAL_WAVE=0`, and the P4-specific `STAGE3_PAIR_ALPHA=1.0` with fold-matched caches. The testing script `stage3/test_P4_ensemble.py` is provided for transparency but is **not** a command to rerun the held-out assessment or inspect protected measurements.

No video, patient metadata, original split manifests, intermediate caches, labels, individual predictions, or checkpoint files are released here. Dataset: https://huggingface.co/datasets/kyegorov/mcd_rppg .

The repo currently has **no granted code license** unless a `LICENSE` file is separately added by authorized owners. Review upstream/third-party intellectual-property rights before selecting a license. Legacy October A2/v4 materials remain accessible through Git history and explicitly marked archived documentation.

## Citation

Please cite: *rPPG-VascNet: Multi-Task Learning for Blood Pressure and Arterial Stiffness Estimation*. The accompanying `CITATION.cff` identifies the manuscript authors. Repository URL: https://github.com/alaahajr90/rPPG-Guided-MultiTask-BP-AS .
