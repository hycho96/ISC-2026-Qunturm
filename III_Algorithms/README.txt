# Algorithm Workflow Notes

This directory contains the chemistry and qDRIFT/SKQD-style workflow material for the tutorial. The workflow has three layers:

1. Generate a toy H2O Hamiltonian and reference states.
2. Sample qDRIFT circuits with CUDA-Q on CPU, NVIDIA GPU, or IQM.
3. Run accelerated CSR post-processing on GPU.

Keep account names, passwords, IQM tokens, and token fragments out of notebooks, logs, and commits.

## Validated During Dry Run

| Step | Status | Notes |
| --- | --- | --- |
| `utils/prepare_toy_hamiltonian.py` | Passed on CPU environment | Produces `results/h2o_ham.csv` and `results/h2o_refs.csv`. |
| `utils/run_qdrift_sampling.py --target qpp-cpu` | CPU smoke path available | Intended for small correctness checks only. |
| `utils/run_qdrift_sampling.py --target nvidia` | Requires GPU node | Not expected to work on CPU-only partitions. |
| `utils/run_qdrift_sampling.py --target iqm` | Requires IQM token and endpoint | Use only after private QPU access is confirmed. |
| `utils/run_csr_postprocessing.py` | GPU-only | Imports CuPy at startup. Add a CPU fallback before using on CPU-only systems. |

## Minimal Environment

The full tutorial environment is large. For a CPU smoke test:

```bash
python3.11 -m venv ~/isc26_py311
source ~/isc26_py311/bin/activate
python -m pip install --upgrade pip
python -m pip install cudaq==0.14.2 pandas numpy openfermion openfermionpyscf pyscf
```

For GPU post-processing, install a CuPy build that matches the CUDA driver/toolkit on the assigned node.

## Generate The Toy Hamiltonian

Run from `III_Algorithms/`:

```bash
mkdir -p results
python utils/prepare_toy_hamiltonian.py \
  --hamiltonian-csv results/h2o_ham.csv \
  --refs-csv results/h2o_refs.csv
```

Expected output includes 14 qubits, 10 electrons, and a CSV with Pauli terms.

## qDRIFT Sampling

Use `qpp-cpu` for a small smoke run:

```bash
python utils/run_qdrift_sampling.py \
  --ham-csv results/h2o_ham.csv \
  --output-csv results/qdrift_counts_cpu_smoke.csv \
  --target qpp-cpu \
  --shots 20 \
  --evolution-time 1 \
  --n-samples 1 \
  --kmax 1 \
  --only-off-diagonal
```

Use `nvidia` only on a GPU partition:

```bash
python utils/run_qdrift_sampling.py \
  --ham-csv results/h2o_ham.csv \
  --output-csv results/qdrift_counts_emulated.csv \
  --target nvidia \
  --shots 10000 \
  --evolution-time 10 \
  --n-samples 10 \
  --kmax 10 \
  --only-off-diagonal
```

Use `iqm` only when the token and endpoint have been provided:

```bash
python utils/run_qdrift_sampling.py \
  --ham-csv results/h2o_ham.csv \
  --output-csv results/qdrift_counts_qpu_iqm.csv \
  --target iqm \
  --target-url "$TARGET_URL" \
  --token-file "$TOKEN_FILE" \
  --shots 100 \
  --evolution-time 1 \
  --n-samples 2 \
  --kmax 2
```

The old `--t` shorthand is still accepted, but `--evolution-time` is clearer and avoids confusion with CUDA-Q target flags in logs and docs.

## Slurm Scripts

The scripts in `slurm/` default to:

```bash
TUTORIAL_ROOT="$HOME/isc26_tutorial"
PYTHON_BIN="$HOME/miniconda3/envs/cudaq-env/bin/python"
```

Override them when your clone or Python environment is elsewhere:

```bash
export TUTORIAL_ROOT="$HOME/path/to/isc26_tutorial"
export PYTHON_BIN="$HOME/isc26_py311/bin/python"
sbatch slurm/00_prepare_toy_hamiltonian.sh
```

Submit these scripts with the private Slurm partition supplied in the attendee handout, for example `sbatch -p <tutorial-partition> slurm/00_prepare_toy_hamiltonian.sh`.

## Notebook Gaps To Warn Attendees About

- The participant notebook contains TODO cells and should not be run with "Run All" until those cells are completed.
- Presenter and solution notebooks include GPU/QPU cells. Run the CPU cells first, then switch targets only after the assigned node and IQM credentials are ready.
- Keep token loading in local environment variables or untracked files such as `$HOME/iqm_token`; do not paste tokens into notebooks.

## Known Implementation Gaps

- `run_csr_postprocessing.py` needs a documented CPU fallback or a clearer CuPy/CUDA installation recipe.
- The IQM endpoint, token delivery process, and partition names should be confirmed in private tutorial instructions before the event.
- The GPU and IQM qDRIFT paths still need final validation on the hardware assigned for ISC 2026.
