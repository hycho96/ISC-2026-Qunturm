#!/usr/bin/bash
#SBATCH -J job_hmhadamard_gpu
#SBATCH -p <gpu-node>
#SBATCH -o ./%x_%j.out
#SBATCH -e ./%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=00:05:00

source ~/HPCQC/isc26_tutorial/II_LRZ-HPCQC/.venv/bin/activate
 
echo ""
echo "----------------------------------------"
echo "Example to submit cudaq-python job on <gpu-node> nodes"
echo "----------------------------------------"

python example1-h-matrix-hadamard.py --device gpu

