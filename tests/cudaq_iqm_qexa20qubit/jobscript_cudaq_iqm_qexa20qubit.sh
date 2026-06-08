#!/usr/bin/bash
#SBATCH -J job_cudaq_qexa54qubit_example
#SBATCH -o ./%x_%j.out
#SBATCH -e ./%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=00:05:00

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")

echo ""
echo "----------------------------------------"
echo "Example to submit cudaq-python job on assigned GPU/QPU nodes"
echo "----------------------------------------"

uv run --project "$SCRIPT_DIR/.." python cudaq_iqm_example_qexa20qubit.py
