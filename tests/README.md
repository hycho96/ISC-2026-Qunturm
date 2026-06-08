# Legacy IQM Connectivity Checks

The `tests/` directory contains small Qiskit and CUDA-Q jobs for checking IQM connectivity from the private tutorial environment. These are lower-level connectivity checks, not the main attendee tutorial path.

Do not commit token files, token fragments, job logs, private hostnames, node names, partitions, or endpoint URLs. The example scripts print only `Token loaded`; keep it that way.

## Directory Layout

| Directory | Backend | Interface |
| --- | --- | --- |
| `qiskit_iqm_eqe54qubit/` | EQE 54-qubit endpoint | Qiskit + IQM provider |
| `qiskit_iqm_qexa20qubit/` | QEXA 20-qubit endpoint | Qiskit + IQM provider |
| `cudaq_iqm_eqe54qubit/` | EQE 54-qubit endpoint | CUDA-Q IQM target |
| `cudaq_iqm_qexa20qubit/` | QEXA 20-qubit endpoint | CUDA-Q IQM target |
| `examples_in_notebooks/` | Notebook variants | Manual/developer checks |

## Access Assumptions

These scripts assume:

- Private GPU/QPU access is available.
- The private Slurm partition exists and is accepting jobs.
- IQM endpoints are reachable from the selected node.
- A tutorial-issued IQM token is available.
- `uv` is installed in the attendee home directory or otherwise available on `PATH`.

If any of these are not true, use the CPU smoke paths documented in the top-level README and module READMEs.

## Environment Setup With uv

Install `uv` if it is not already available:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

Create the environment from the `tests/` directory:

```bash
cd ~/isc26_tutorial/tests
uv sync
```

This creates `tests/.venv/` from `tests/uv.lock`. The Slurm `.sh` scripts invoke `uv run --project "$SCRIPT_DIR/.."`, so no separate activation step is needed.

The older `.cmd` scripts are kept for reference and for sites that still use the historical Conda layout. Prefer the `.sh` scripts for the current tutorial workflow.

## Token Files And Endpoint URL

The current scripts expect token files one directory above each backend-specific script:

```bash
cd ~/isc26_tutorial/tests
printf '%s' '<eqe-token>' > .iqmclient_eqe1_token
printf '%s' '<qexa-token>' > .iqmclient_qexa_token
chmod 600 .iqmclient_*_token
```

Set the private tutorial endpoint URL in the submitting shell:

```bash
export IQM_SERVER_URL="<tutorial-iqm-endpoint-url>"
```

These token files are gitignored. Do not use `echo` if it risks adding accidental whitespace; `printf '%s'` is safer.

## Submit Jobs

Submit from inside the backend-specific directory. Pass the private partition assigned in the attendee handout, or add it to the job script locally:

```bash
cd ~/isc26_tutorial/tests/qiskit_iqm_eqe54qubit
sbatch -p <tutorial-partition> jobscript_qiskit_iqm_eqe54qubit_example.sh

cd ../qiskit_iqm_qexa20qubit
sbatch -p <tutorial-partition> jobscript_qiskit_iqm_qexa20qubit_example.sh

cd ../cudaq_iqm_eqe54qubit
sbatch -p <tutorial-partition> jobscript_cudaq_iqm_eqe54qubit.sh

cd ../cudaq_iqm_qexa20qubit
sbatch -p <tutorial-partition> jobscript_cudaq_iqm_qexa20qubit.sh
```

The EQE CUDA-Q directory also includes a small shot-based hybrid PyTorch + CUDA-Q demo:

```bash
cd ~/isc26_tutorial/tests/cudaq_iqm_eqe54qubit
sbatch -p <tutorial-partition> jobscript_cudaq_iqm_eqe54qubit-hybrid.sh
```

Monitor jobs:

```bash
squeue -u "$USER"
```

Slurm writes `*.out` and `*.err` files in the submit directory. Those logs are gitignored and should stay local.

## File Overview

| File | Description |
| --- | --- |
| `tests/pyproject.toml` | uv-managed Python dependencies for the connectivity checks. |
| `tests/uv.lock` | Locked dependency set for reproducible setup. |
| `cudaq_iqm_eqe54qubit/hybrid_sin_qpu_demo_shots.py` | Shot-based hybrid PyTorch + CUDA-Q teaching example. |
| `cudaq_iqm_eqe54qubit/jobscript_cudaq_iqm_eqe54qubit-hybrid.sh` | Slurm wrapper for the hybrid teaching example. |
| `*_eqe54qubit/*.sh` and `*_qexa20qubit/*.sh` | uv-based Slurm wrappers for Qiskit and CUDA-Q connectivity checks. |
| `*.cmd` | Legacy Conda-based Slurm wrappers retained for older environments. |

## Troubleshooting

**401 Unauthorized**

Check that the correct token file exists, has mode `600`, and contains only the token:

```bash
ls -l ../.iqmclient_*_token
python - <<'PY'
from pathlib import Path
for path in Path("..").glob(".iqmclient_*_token"):
    print(path, "bytes=", len(path.read_text().strip()))
PY
```

Do not print token prefixes or suffixes while debugging.

**`uv: command not found` in Slurm**

Run the uv install command from this README. The `.sh` job scripts prepend `$HOME/.local/bin` to `PATH`, but your site may require reloading the shell after installation.

**Partition unavailable**

Submit with the private partition assigned for the tutorial, or run the CPU smoke tests outside this directory.

**Endpoint URL missing**

Set `IQM_SERVER_URL` in the shell that submits the job. The scripts intentionally fail fast if it is not set.
