#!/usr/bin/bash
#SBATCH -J job_cudaq_qexa54qubit_example
#SBATCH -p <gpu-node>
#SBATCH -o ./%x_%j.out
#SBATCH -e ./%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=00:05:00

source ~/export_conda_env.sh
conda activate cudaq-gpu-env 
 
echo ""
echo "----------------------------------------"
echo "Example to submit cudaq-python job on <gpu-node> nodes"
echo "----------------------------------------"

~/conda/x86_64/envs/cudaq-gpu-env/bin/python cudaq_iqm_example_qexa20qubit.py 

