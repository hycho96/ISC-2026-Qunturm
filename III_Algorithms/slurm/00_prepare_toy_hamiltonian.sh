#!/bin/bash
#SBATCH --job-name=isc26_prepare_h2o
#SBATCH --partition=<tutorial-partition>
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

cd "$HOME/projects/isc26_tutorial/III_Algorithms" || exit 1

mkdir -p results logs

PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/cudaq-env/bin/python}"

echo "=== Prepare toy Hamiltonian ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Python: $PYTHON_BIN"
echo ""

"$PYTHON_BIN" utils/prepare_toy_hamiltonian.py \
    --hamiltonian-csv results/h2o_ham.csv \
    --refs-csv results/h2o_refs.csv

echo ""
echo "=== Done: $(date) ==="