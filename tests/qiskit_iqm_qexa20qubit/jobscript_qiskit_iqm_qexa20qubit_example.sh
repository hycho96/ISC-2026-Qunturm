#!/usr/bin/bash
#SBATCH -J job_qiskit_iqm_qexa20qubit
#SBATCH -p <gpu-node>
#SBATCH -o ./%x_%j.out
#SBATCH -e ./%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=00:05:00

export PATH="$HOME/.local/bin:$PATH"
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")

echo ""
echo "----------------------------------------"
echo "Example to submit qiskit-python job on <gpu-node> nodes"
echo "Quantum task: QEXA 20-qubit backend"
echo "----------------------------------------"

uv run --project "$SCRIPT_DIR/.." python qiskit_iqm_qexa20qubit_example_via_hpcqc.py

