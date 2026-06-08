#!/bin/bash
#SBATCH --job-name=isc26_accel_postproc
#SBATCH --partition=<tutorial-partition>
#SBATCH --output=../logs/accelerated_postproc_%j.out
#SBATCH --error=../logs/accelerated_postproc_%j.err

TUTORIAL_ROOT="${TUTORIAL_ROOT:-$HOME/isc26_tutorial}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/cudaq-env/bin/python}"

echo "=== Accelerated CSR post-processing ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'none')"
echo "Python: $PYTHON_BIN"
echo ""

cd "$TUTORIAL_ROOT/III_Algorithms" || exit 1
mkdir -p results logs

"$PYTHON_BIN" utils/run_csr_postprocessing.py \
    --counts-csv results/qdrift_counts_emulated.csv \
    --hamiltonian-csv results/h2o_ham.csv \
    --output-csv results/energies_emulated.csv

echo ""
echo "=== Done: $(date) ==="
