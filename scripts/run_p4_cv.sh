#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${ALLOW_RESEARCH_TRAINING:-0}" != "1" ]]; then
  echo 'Refusing to train: ALLOW_RESEARCH_TRAINING=1 required on research Linux host.' >&2
  exit 2
fi
exec bash ./run_stage3_paired.sh P4
