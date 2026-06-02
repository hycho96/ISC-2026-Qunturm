#!/usr/bin/bash
#SBATCH -J job_cudaq_eqe54qubit_example-hybrid
#SBATCH -p <gpu-node>
#SBATCH -o ./%x_%j.out
#SBATCH -e ./%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=00:05:00

export PATH="$HOME/.local/bin:$PATH"
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")

echo ""
echo "----------------------------------------"
echo "Example to submit cudaq-python job on <gpu-node> nodes"
echo "----------------------------------------"

uv run --project "$SCRIPT_DIR/.." python hybrid_sin_qpu_demo_shots.py --device cuda --target nvidia --epochs 10 --shots 500 --benchmark
