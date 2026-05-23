#!/usr/bin/bash
#SBATCH -J job_qiskit_iqm_qexa20qubit
#SBATCH -p <gpu-node>
#SBATCH -o ./%x_%j.out
#SBATCH -e ./%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=00:05:00

source ~/export_conda_env.sh
conda activate cudaq-gpu-env 
 
echo ""
echo "----------------------------------------"
echo "Example to submit qiskit-python job on <gpu-node> nodes"
echo "Quantum task: QEXA 20-qubit backend"
echo "----------------------------------------"

~/conda/x86_64/envs/cudaq-gpu-env/bin/python qiskit_iqm_qexa20qubit_example_via_hpcqc.py

