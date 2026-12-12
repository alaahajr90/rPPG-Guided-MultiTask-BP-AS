# rPPG-VascNet installation and validation

**Purpose:** Install a separate environment for reading source and running synthetic smoke tests. This does not recreate protected data, original fold checkpoints or the manuscript's results.

## Hardware and environment

The original research machine used Linux and an NVIDIA GeForce RTX 3060. At the research-machine software audit, the *currently active* `rppg_toolbox` environment reported: Python 3.9.23, PyTorch 2.5.1 (CUDA build 11.8), NumPy 1.26.4, SciPy 1.13.1, h5py 3.10.0, pandas 2.2.2, scikit-learn 1.4.2, OpenCV 4.9.0.80, Pillow 11.1.0 and matplotlib 3.9.2. This is **not** proof that every historical training run used exactly these versions.

For a new isolated smoke-test environment, use PyTorch CPU or compatible GPU wheels and install the listed Python dependencies; see `../requirements-recommended.txt` as an *example profile*, not a definitive training lock. On the MacBook no research model training is required.

```bash
python -m unittest discover -s tests -v
python scripts/release_readiness_check.py
```

## Scientific settings

- Stage 1: frozen subject roster; 540 development / 60 held-out, 10 subject-exclusive folds.
- Stage 2: source `stage2/` requires `CAL_RUN_ROOT` and `CAL_WAVE=0` for active *correlation-only* loss.
- Stage 3 P4: source `stage3/` requires `CAL_RUN_ROOT`, `STAGE3_PAIRED_OUTPUT` and `STAGE3_PAIR_ALPHA=1.0` for selected paired-state loss.
- Stage 3 requires matched frozen Stage-2 fold checkpoints and cached waveform/F7 outputs. The CSVs/HDF5/checkpoints are deliberately omitted from this release.
- Frozen ten-fold model ensemble: no full-development refit; avoid rerunning the previously evaluated independent test for exploratory model selection.

If you want to attempt a new full independent numerical reproduction, obtain the dataset from its original authors, obtain authorization for subject manifests and original checkpoints, and document the resulting environment/provenance separately.
