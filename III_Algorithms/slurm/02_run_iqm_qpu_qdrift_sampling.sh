#!/bin/bash
#SBATCH --job-name=isc26_iqm_qdrift
#SBATCH --partition=<tutorial-partition>
#SBATCH --output=../logs/iqm_qdrift_%j.out
#SBATCH --error=../logs/iqm_qdrift_%j.err

echo "=== ISC26 Tutorial: IQM QPU qDRIFT Sampling ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'none')"
echo ""

TUTORIAL_ROOT="${TUTORIAL_ROOT:-$HOME/isc26_tutorial}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/cudaq-env/bin/python}"
TARGET_URL="${TARGET_URL:-<iqm-target-url>"
TOKEN_FILE="${TOKEN_FILE:-$HOME/iqm_token}"

cd "$TUTORIAL_ROOT/III_Algorithms" || exit 1
mkdir -p results logs

"$PYTHON_BIN" utils/run_qdrift_sampling.py \
    --ham-csv results/h2o_ham.csv \
    --refs-csv results/h2o_refs.csv \
    --output-csv results/qdrift_counts_qpu_iqm.csv \
    --target iqm \
    --target-url "$TARGET_URL" \
    --token-file "$TOKEN_FILE" \
    --shots 100 \
    --evolution-time 1 \
    --n-samples 2 \
    --kmax 2

echo ""
echo "=== Done: $(date) ==="
