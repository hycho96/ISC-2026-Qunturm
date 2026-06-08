# Accelerated Quantum Supercomputing

## A Hands-On Tutorial on Quantum-Classical Hybrid Workflows Executed on QPUs and GPUs

> ISC High Performance 2026 Tutorial

This repository contains the tutorial materials for running CUDA-Q, IQM, quantum-algorithm, and QEC examples on LRZ systems. The intended tutorial path is LRZ first: start on an LRZ login/compute node, run the CPU smoke tests, then move to the GPU/QPU paths once the assigned partition and IQM credentials are confirmed.

Do not commit LRZ account names, passwords, IQM tokens, token fragments, or job logs that print credentials. Use placeholders in documentation and keep secrets in local environment variables or untracked token files.

## Repository Structure

```text
isc26_tutorial/
|-- II_LRZ-HPCQC/        CUDA-Q introductory notebooks and LRZ Slurm examples
|-- III_Algorithms/      qDRIFT/SKQD-style chemistry workflow utilities and notebooks
|-- IV_QEC/              QEC notebook, images, and standalone CUDA-Q experiment
|-- tests/               Lower-level IQM connectivity checks for <private-cluster>/<gpu-node>
`-- README.md            This overview
```

## Validated Dry-Run Status

The following items were tested during a pre-tutorial dry run. Treat this as the current known-good baseline and update it as LRZ access changes.

| Area | Status | Notes |
| --- | --- | --- |
| `II_LRZ-HPCQC/example1` | Passed on LRZ CPU partition | Notebook converted with `nbconvert`, then ran with CUDA-Q `qpp-cpu`. |
| `II_LRZ-HPCQC/example2` | Passed on LRZ CPU partition | Notebook converted with `nbconvert`, then ran with CUDA-Q `qpp-cpu`. |
| `III_Algorithms/utils/prepare_toy_hamiltonian.py` | Passed on LRZ CPU partition | Generates the H2O Hamiltonian and reference CSV files. |
| `III_Algorithms/utils/run_qdrift_sampling.py` | CPU smoke path available | Use `--target qpp-cpu` for a small CPU smoke run. GPU and IQM runs still require the correct LRZ partition and credentials. |
| `III_Algorithms/utils/run_csr_postprocessing.py` | GPU-only at present | Imports CuPy and is not expected to run on CPU-only LRZ nodes. |
| `IV_QEC/experiment_442.py` | CPU section passed | QPU section requires a valid IQM token and reachable IQM endpoint. |
| <private-cluster>/<gpu-node> and IQM device paths | Access dependent | Verify the assigned LRZ route and partitions before the tutorial. |

## Attendee Quick Start On LRZ

Clone the repository after logging in to the LRZ system assigned for the tutorial:

```bash
git clone https://github.com/zohimchandani/isc26_tutorial.git
cd isc26_tutorial
```

For a CPU-only smoke test on a standard LRZ cluster node:

```bash
python3.11 -m venv ~/isc26_py311
source ~/isc26_py311/bin/activate
python -m pip install --upgrade pip
python -m pip install cudaq==0.14.2 matplotlib pandas nbconvert torch openfermion openfermionpyscf pyscf
```

Then run the introductory CUDA-Q examples:

```bash
cd II_LRZ-HPCQC
python -m nbconvert --to script example1/hmatrix_superposition.ipynb --output-dir example1
python -m nbconvert --to script example2/hybrid_qnn.ipynb --output-dir example2

cd example1
MPLBACKEND=Agg python hmatrix_superposition.py

cd ../example2
MPLBACKEND=Agg python hybrid_qnn.py
```

Generate the chemistry inputs:

```bash
cd ../../III_Algorithms
python utils/prepare_toy_hamiltonian.py \
  --hamiltonian-csv results/h2o_ham.csv \
  --refs-csv results/h2o_refs.csv
```

Run a small qDRIFT CPU smoke test:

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

## LRZ Workflow Notes

- The `II_LRZ-HPCQC` Slurm scripts target <private-cluster>/<gpu-node> GPU nodes and assume `uv` is available.
- If <private-cluster>/<gpu-node> is unavailable, use the CPU smoke-test path above on the LRZ machine you can access.
- First-time Python environments can be large. The validated environment with CUDA-Q, PyTorch, and chemistry packages was close to 10 GB.
- Generate Python scripts from the notebooks before submitting the `II_LRZ-HPCQC` jobs; the generated scripts are intentionally gitignored.
- IQM QPU runs require a tutorial-issued token and a reachable IQM endpoint from the selected LRZ system.

## Module Guides

- [LRZ HPCQC examples](II_LRZ-HPCQC/README.md)
- [Algorithm workflow notes](III_Algorithms/README.txt)
- [QEC workflow notes](IV_QEC/README.md)
- [Legacy IQM connectivity checks](tests/README.md)

## Remaining Documentation Gaps

- Confirm the exact LRZ tutorial account onboarding path, partitions, and <private-cluster>/<gpu-node> availability before attendees arrive.
- Add the final IQM endpoint names and token-delivery instructions in a private channel or attendee handout, not in this public repository.
- Add a license file before public redistribution if Apache 2.0 or another license is intended.
