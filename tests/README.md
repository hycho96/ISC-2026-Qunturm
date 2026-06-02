# Running Tests on LRZ <private-cluster> (<gpu-node> CPU + NVIDIA GPU + IQM QPU)

This guide walks through everything needed to run the example scripts on LRZ <private-cluster>: SSH access, uv setup, virtual environment creation, and submitting SLURM jobs that offload circuits to the IQM QPU.

---

## 1. SSH Access to <gpu-node> Node (<gpu-node-family>)

<gpu-node> nodes (part of the <private-cluster> system) have tight integration to the IQM QPU server (hosted at `<qpu-node>.<private-cluster>.lrz.de`).

```bash
# Log in to a <gpu-node> node jumping via the <private-cluster> login node
ssh <gpu-node> -J <username>@<lrz-cluster-gateway>
```

> All subsequent steps are run on `<gpu-node>`.

---

## 2. Install uv Locally

Install uv into your home directory — no admin rights needed.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

# Make uv available in the current shell session
source $HOME/.local/bin/env
```

---

## 3. Create the Virtual Environment

uv reads `tests/pyproject.toml` and manages the environment automatically. Run once from the `tests/` directory:

```bash
cd tests/
uv sync
```

> This creates `tests/.venv/` with Python 3.11 and all pinned dependencies. No separate activation step is needed — the job scripts invoke `uv run`, which uses the environment automatically.

---

## 4. Install Required Packages

Dependencies are declared in `tests/pyproject.toml`. They are installed automatically by `uv sync` (step above). To add or update a package:

```bash
# From the tests/ directory
uv add <package>       # add a new dependency
uv lock --upgrade      # re-resolve all versions
```

---

## 5. Set Up the IQM Authentication Token

You will receive an IQM access token for the tutorial session. Save it to a file in the `tests/` directory:

```bash
# From inside the tests/ directory
echo "<your-token-here>" > .iqmclient_token
chmod 600 .iqmclient_token   # restrict permissions
```


---

## 6. Submit Jobs via SLURM

From inside the `tests/` directory:

```bash
# Submit the Qiskit + IQM job
sbatch jobscript_qiskit_iqm_example.sh

# Submit the CUDA-Q + IQM job
sbatch jobscript_cudaq_iqm_example.sh
```

Monitor job status:

```bash
squeue -u $USER          # show your jobs in the queue
```

Once the job finishes, check the output and error logs:

```bash
# Logs are written to the tests/ directory as <jobname>_<jobid>.out / .err
cat cudaq_iqm_<gpu-node>_<jobid>.out
cat cudaq_iqm_<gpu-node>_<jobid>.err
```

---

## File Overview

| File | Description |
|------|-------------|
| `qiskit_iqm_example_run_via_hpcqc.py` | 3-qubit GHZ circuit submitted to IQM QPU via Qiskit |
| `cudaq_iqm_example_run_via_hpcqc.py` | Same circuit via CUDA-Q IQM target |
| `jobscript_qiskit_iqm_example.sh` | SLURM job script for the Qiskit example |
| `jobscript_cudaq_iqm_example.sh` | SLURM job script for the CUDA-Q example |
| `pyproject.toml` | uv-managed Python dependencies |
| `.iqmclient_token` | IQM auth token — **not committed, gitignored** |

---

## Troubleshooting

**401 Unauthorized from IQM server**
- Check the token file exists and has no trailing whitespace: `cat -A .iqmclient_token` (should not show `$` on a line by itself after the token)
- For CUDA-Q scripts, the token must be set in the environment before `import cudaq` — the job scripts handle this automatically

**`uv: command not found` in SLURM job**
- Make sure uv was installed (see Step 2) and that `$HOME/.local/bin` is on your `PATH`
- The job scripts prepend `$HOME/.local/bin` to `PATH` automatically