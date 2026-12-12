# Software dependencies and provenance

The following were observed on the Linux research workstation during a **later audit**. They are not a complete or historically timestamped environment export.

| Package | Observed version |
|---|---|
| Python | 3.9.23 |
| PyTorch | 2.5.1, CUDA build 11.8 |
| NumPy | 1.26.4 |
| SciPy | 1.13.1 |
| h5py | 3.10.0 |
| pandas | 2.2.2 |
| scikit-learn | 1.4.2 |
| OpenCV (`opencv-python`) | 4.9.0.80 |
| Pillow | 11.1.0 |
| matplotlib | 3.9.2 |
| tqdm | 4.66.4 |
| GPU | NVIDIA GeForce RTX 3060 |

The existing `requirements-recommended.txt` and `environment.example.yml` remain **suggested fresh-install examples**. They should never be described as the original historical training lock. GitHub Actions installs a CPU PyTorch wheel for synthetic tests only.
