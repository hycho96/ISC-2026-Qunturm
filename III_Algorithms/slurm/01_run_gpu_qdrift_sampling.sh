#!/bin/bash
#SBATCH --job-name=isc26_gpu_qdrift
#SBATCH --partition=<tutorial-partition>
#SBATCH --output=../logs/gpu_qdrift_%j.out
#SBATCH --error=../logs/gpu_qdrift_%j.err

echo "=== ISC26 Tutorial: GPU qDRIFT Sampling ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'none')"
echo ""

TUTORIAL_ROOT="${TUTORIAL_ROOT:-$HOME/isc26_tutorial}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/cudaq-env/bin/python}"

cd "$TUTORIAL_ROOT/III_Algorithms" || exit 1
mkdir -p results logs

"$PYTHON_BIN" utils/run_qdrift_sampling.py \
    --ham-csv results/h2o_ham.csv \
    --num-electrons 10 \
    --output-csv results/qdrift_counts_emulated.csv \
    --target nvidia \
    --shots 10000 \
    --evolution-time 10 \
    --n-samples 10 \
    --kmax 10 \
    --only-off-diagonal

echo ""
echo "=== Done: $(date) ==="
