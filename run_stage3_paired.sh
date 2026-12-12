#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

EXPERIMENT="${1:-P2}"

case "$EXPERIMENT" in
    P4) ALPHA="1.0000"; NAME="P4_pair_10000";;
    P1)
        ALPHA="0.3322"
        NAME="P1_pair_03322"
        ;;
    P2)
        ALPHA="0.6644"
        NAME="P2_pair_06644"
        ;;
    P3)
        ALPHA="1.3289"
        NAME="P3_pair_13289"
        ;;
    *)
        echo "Invalid experiment. Use P1, P2 or P3."
        exit 1
        ;;
esac

export CAL_RUN_ROOT="$PWD/runs/corr_mae"

export STAGE3_PAIRED_OUTPUT="$PWD/runs/stage3_paired_study/$NAME"

export STAGE3_PAIR_ALPHA="$ALPHA"

export STAGE3_EPOCHS_OVERRIDE=180
export STAGE3_PATIENCE_OVERRIDE=28

export PYTHONPATH="$PWD/stage3_paired_study"

mkdir -p "$STAGE3_PAIRED_OUTPUT"

exec 9>"$PWD/runs/stage3_paired_study/.lock"
flock -n 9 || {
    echo "Another paired study is running."
    exit 1
}

exec > >(tee -a "$STAGE3_PAIRED_OUTPUT/pipeline.log") 2>&1

echo "=========================================="
echo "STAGE 3 PAIRED LOSS STUDY"
echo "Experiment: $EXPERIMENT"
echo "Paired alpha: $ALPHA"
echo "Start: $(date)"
echo "=========================================="

python - <<'PY'
import torch
import json
import math
import hashlib
from pathlib import Path
import config_stage3 as c

assert torch.cuda.is_available(), "CUDA unavailable"

print("GPU:", torch.cuda.get_device_name(0))

assert c.V11_MAE_WEIGHT == 1.0
assert c.V11_RMSE_WEIGHT == 0.0
assert c.V11_CCC_WEIGHT == 0.0
assert c.V11_VARIANCE_WEIGHT == 0.0
assert c.V14_PAIR_WEIGHT > 0

for w in [
    c.V11_SBP_WEIGHT,
    c.V11_DBP_WEIGHT,
    c.V11_STIFFNESS_WEIGHT
]:
    assert math.isclose(w, 1/3)

assert c.EPOCHS == 180
assert c.PATIENCE == 28
assert c.SEED == 42
assert not c.EVALUATE_BLIND_DURING_TRAINING

old = c.RUN_ROOT / "stage3"

assert old.is_dir()
assert c.OUTPUT_ROOT.resolve() != old.resolve()

assert c.CACHE_ROOT.resolve() == (
    c.RUN_ROOT / "wave_cache"
).resolve()

assert c.LATENT_CACHE_ROOT.resolve() == (
    c.RUN_ROOT / "latent_cache"
).resolve()

contract_file = (
    old / "protocol/stage3_training_contract.json"
)

with contract_file.open() as f:
    baseline = json.load(f)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024*1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

print("\nVERIFYING FROZEN INPUTS")

for k in range(1, 11):

    fold = f"fold_{k:02d}"

    ck = (
        c.STAGE2_FOLDS_ROOT / fold /
        "checkpoints" /
        c.STAGE2_FOLD_CHECKPOINT_NAME
    )

    assert ck.is_file(), f"Missing: {ck}"

    expected = baseline[
        "stage2_fold_checkpoint_sha256"
    ][fold]

    assert sha256(ck) == expected, (
        f"Checkpoint mismatch: {fold}"
    )

    assert (c.CACHE_ROOT / fold).is_dir()
    assert (c.LATENT_CACHE_ROOT / fold).is_dir()

    assert (
        old / "folds" / fold / "COMPLETED.json"
    ).is_file()

    print(fold, "PASS")

print("\nACTIVE LOSS CONFIGURATION")

for name in [
    "V11_MAE_WEIGHT",
    "V14_PAIR_WEIGHT",
    "V11_CCC_WEIGHT",
    "V11_RMSE_WEIGHT",
    "V11_VARIANCE_WEIGHT",
    "V11_SBP_WEIGHT",
    "V11_DBP_WEIGHT",
    "V11_STIFFNESS_WEIGHT"
]:
    print(name, "=", getattr(c, name))

print("Wave cache:", c.CACHE_ROOT)
print("Latent cache:", c.LATENT_CACHE_ROOT)
print("Output:", c.OUTPUT_ROOT)

print("\nPREFLIGHT PASSED")
PY

echo "STARTING STAGE 3 ONLY"

python -u \
    stage3_paired_study/train_stage3_cv.py \
    --resume

echo "=========================================="
echo "TRAINING COMPLETE"
echo "Experiment: $EXPERIMENT"
echo "Finish: $(date)"
echo "Results: $STAGE3_PAIRED_OUTPUT"
echo "=========================================="
