#!/usr/bin/bash
#SBATCH -J qiskit_iqm_<gpu-node>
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
echo "----------------------------------------"

~/conda/x86_64/envs/cudaq-gpu-env/bin/python qiskit_iqm_example_run_via_hpcqc.py

