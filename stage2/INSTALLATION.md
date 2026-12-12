# Stage 2 installation and safety

Original development was conducted on Linux. The observed `rppg_toolbox` environment at a later audit used Python 3.9.23, PyTorch 2.5.1, CUDA build 11.8, and an NVIDIA GeForce RTX 3060. That observation does **not** establish an exact dated environment lock for every experiment.

The selected final correlation objective needs `CAL_RUN_ROOT` and `CAL_WAVE=0`. Original paths in source are Linux-specific and require private frozen folds/checkpoints; do not attempt to train the pipeline on a MacBook by running source commands.

Safe CI check: `python -m unittest discover -s tests -v`. No model training or held-out inference is performed.
