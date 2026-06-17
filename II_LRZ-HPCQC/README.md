# Hands-On CUDA-Q Examples

This module contains the introductory CUDA-Q notebooks and Slurm scripts for the tutorial. The private tutorial target includes GPU and IQM connectivity, but the examples also have a CPU smoke-test path for systems where the private GPU/QPU environment is not available.

Never write account details, passwords, IQM tokens, token fragments, partition names, or IQM endpoint URLs into this repository. Keep those values in the private attendee handout, exported environment variables, or untracked local files.

## What Was Validated

| Example | Validated path | Notes |
| --- | --- | --- |
| `example1/hmatrix_superposition.ipynb` | CPU environment with CUDA-Q `qpp-cpu` | Converted to Python with `nbconvert`, then ran end to end. |
| `example2/hybrid_qnn.ipynb` | CPU environment with CUDA-Q `qpp-cpu` | Converted to Python with `nbconvert`, then ran end to end. |
| `jobscript_gpu_example1.sh` and `jobscript_gpu_example2.sh` | Not validated in this dry run | These require the private GPU/QPU environment. |

## Access to LRZ BEAST Node

If your account has been granted access to the cluster, follow the instructions below.

### Step 1 — Login to BEAST

```bash
ssh -J <username>@qclogin.srv.lrz.de <username>@login.beast.lrz.de
```

### Step 2 — Login to Wolpertinger

```bash
ssh <username>@wolpy01
```

### Optional: Configure SSH Login

Add the following to `~/.ssh/config` to avoid typing the full command each time:

```
Host beast-login
    HostName login.beast.lrz.de
    User <your-username>
    ProxyJump qclogin.srv.lrz.de
    ServerAliveInterval 90
```

With this configuration, logging in to BEAST is simplified to:

```bash
ssh beast-login
```

Then from BEAST, log in to Wolpertinger:

```bash
ssh wolpy01
```

If the private GPU/QPU environment is unavailable during setup, use the CPU fallback below to confirm the tutorial software works.

## Environment Setup With uv

On the assigned system, install `uv` if it is not already available:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

Clone the repository and create the pinned environment:

```bash
git clone https://github.com/zohimchandani/isc26_tutorial.git
cd isc26_tutorial/II_LRZ-HPCQC
uv sync
```

This creates `.venv/` from `uv.lock`. The first sync can take several minutes and may consume multiple GB of storage because CUDA-Q, PyTorch, and GPU support packages are large.

## Generate Python Scripts Before sbatch

The Slurm job scripts run generated `.py` files. Those generated files are intentionally gitignored, so attendees must create them after cloning:

```bash
cd ~/isc26_tutorial/II_LRZ-HPCQC
uv run python -m nbconvert --to script example1/hmatrix_superposition.ipynb --output-dir example1
uv run python -m nbconvert --to script example2/hybrid_qnn.ipynb --output-dir example2
```

If `uv run jupyter nbconvert` fails because the `jupyter` launcher is missing, use `uv run python -m nbconvert` as shown above.


## IQM Authentication

Two QPU paths are available, each using a different endpoint variable.

**`DEVICE = "qpu"` (example1) / `INFERENCE_TARGET = "iqm-resonance"` (example2)** — IQM Resonance cloud endpoint:

```bash
export IQM_TOKEN="<tutorial-token>"
export IQM_TARGET_URL="<resonance-endpoint>"
sbatch jobscript_gpu_example1.sh   # or example2
```

**`DEVICE = "hpcqc"` (example1) / `INFERENCE_TARGET = "iqm-hpcqc"` (example2)** — private LRZ cluster endpoint:

```bash
export IQM_TOKEN="<tutorial-token>"
export IQM_SERVER_URL="<private-lrz-endpoint>"
sbatch jobscript_gpu_example1.sh   # or example2
```

`sbatch` inherits exported variables from the submitting shell. Do not echo the token into logs. Do not commit token files.


## Submit GPU/QPU Jobs

From the relevant example directory:

```bash
cd ~/isc26_tutorial/II_LRZ-HPCQC/example1
sbatch -p <tutorial-partition> jobscript_gpu_example1.sh

cd ../example2
sbatch -p <tutorial-partition> jobscript_gpu_example2.sh
```

Monitor jobs and inspect logs:

```bash
squeue -u "$USER"
cat job_hmhadamard_gpu_<jobid>.out
cat job_hmhadamard_gpu_<jobid>.err
```

## CPU Fallback

Use this path when the private GPU/QPU environment is not reachable or when attendees need a quick sanity check before GPU/QPU work:

```bash
python3.11 -m venv ~/isc26_py311
source ~/isc26_py311/bin/activate
python -m pip install --upgrade pip
python -m pip install cudaq==0.14.2 matplotlib pandas nbconvert torch

git clone https://github.com/zohimchandani/isc26_tutorial.git
cd isc26_tutorial/II_LRZ-HPCQC
python -m nbconvert --to script example1/hmatrix_superposition.ipynb --output-dir example1
python -m nbconvert --to script example2/hybrid_qnn.ipynb --output-dir example2
```

Run the scripts interactively:

```bash
cd example1
MPLBACKEND=Agg python hmatrix_superposition.py

cd ../example2
MPLBACKEND=Agg python hybrid_qnn.py
```

Or submit small CPU jobs to the partition assigned in the private handout:

```bash
sbatch -p <cpu-partition> --time=00:10:00 --wrap='cd ~/isc26_tutorial/II_LRZ-HPCQC/example1 && MPLBACKEND=Agg ~/isc26_py311/bin/python hmatrix_superposition.py'
sbatch -p <cpu-partition> --time=00:15:00 --wrap='cd ~/isc26_tutorial/II_LRZ-HPCQC/example2 && MPLBACKEND=Agg ~/isc26_py311/bin/python hybrid_qnn.py'
```

Replace `<cpu-partition>` with the private partition name provided for the tutorial.



## Related Connectivity Checks

The lower-level Qiskit and CUDA-Q IQM connectivity checks live under `../tests`. Those examples now include a uv-managed environment in `tests/pyproject.toml`; see `tests/README.md` for the dedicated workflow.

## Troubleshooting

**`uv: command not found`**

Run the install command from the setup section and reload your shell with `source "$HOME/.local/bin/env"`.

**Generated script is missing**

Run the `python -m nbconvert` commands in this README before calling `sbatch`.

**401 Unauthorized from IQM**

Confirm that `IQM_TOKEN` is set in the shell that submits the job and that the endpoint is reachable from the selected system.

**Job remains pending**

Check `squeue -u "$USER"` and the private system-status instructions from the attendee handout.

**No GPU detected**

You are probably on a CPU-only node or partition. Use the CPU fallback path, or move to the GPU partition assigned for the tutorial in the private handout.
