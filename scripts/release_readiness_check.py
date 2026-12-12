#!/usr/bin/env python3
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
checks={
    "Stage 1":(ROOT/'stage1/model_stage1.py').is_file(),
    "Stage 2 correlation-only source":(ROOT/'stage2/config_stage2.py').is_file(),
    "Stage 3 P4 selected source":(ROOT/'stage3/config_stage3.py').is_file(),
    "P4 held-out source":(ROOT/'stage3/test_P4_ensemble.py').is_file(),
    "QC v2":(ROOT/'preprocessing/qcv2/07_final_preflight_v2.py').is_file(),
    "P4 source hashes":(ROOT/'provenance/VASCNET_P4_SOURCE_SHA256.json').is_file(),
}
for k,v in checks.items(): print(('PASS' if v else 'FAIL')+' '+k)
print('License file present:',(ROOT/'LICENSE').exists())
print('This does NOT validate historical checkpoints, permissions, or manuscript metrics.')
if not all(checks.values()):raise SystemExit(1)
