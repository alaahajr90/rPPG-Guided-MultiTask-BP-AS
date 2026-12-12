#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CAL_RUN_ROOT:=$PWD/runs/corr_mae}"
export CAL_RUN_ROOT
export CAL_WAVE=0
if [[ "${ALLOW_RESEARCH_TRAINING:-0}" != "1" ]]; then
  echo 'Refusing to train: ALLOW_RESEARCH_TRAINING=1 required on research Linux host.' >&2
  exit 2
fi
python -u stage2/train_stage2_cv.py --skip-final --resume
