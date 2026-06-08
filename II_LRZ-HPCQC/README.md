# Hands-On CUDA-Q Examples On LRZ

This module contains the introductory CUDA-Q notebooks and Slurm scripts for LRZ. The primary tutorial target is <private-cluster>/<gpu-node> with NVIDIA GPU and IQM connectivity, but the examples also have a CPU smoke-test path for LRZ systems where <private-cluster> is not available.

Never write LRZ account details, passwords, IQM tokens, or token fragments into this repository. Keep tokens in exported environment variables or untracked local files.

## What Was Validated

| Example | Validated path | Notes |
| --- | --- | --- |
| `example1/hmatrix_superposition.ipynb` | LRZ CPU node with CUDA-Q `qpp-cpu` | Converted to Python with `nbconvert`, then ran end to end. |
| `example2/hybrid_qnn.ipynb` | LRZ CPU node with CUDA-Q `qpp-cpu` | Converted to Python with `nbconvert`, then ran end to end. |
| `jobscript_gpu_example1.sh` and `jobscript_gpu_example2.sh` | Not validated in this dry run | These target `<gpu-node>` and require <private-cluster>/<gpu-node> access. |

## <private-cluster>/<gpu-node> Access Pattern

Use the LRZ access route assigned for the tutorial. A typical <private-cluster>/<gpu-node> route looks like this:

```bash
ssh <username>@<lrz-login-gateway>
ssh <username>@<lrz-cluster-gateway>
ssh <gpu-node>
```

Some sites also allow a jump-host form:

```bash
ssh <gpu-node> -J <username>@<lrz-cluster-gateway>
```

<private-cluster> is a research testbed, so node names and availability can change. If <gpu-node> is unavailable during setup, use the CPU fallback below to confirm the tutorial software works.

## Environment Setup With uv

On <gpu-node>, install `uv` if it is not already available:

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

## Submit <gpu-node> Jobs

From the relevant example directory:

```bash
cd ~/isc26_tutorial/II_LRZ-HPCQC/example1
sbatch jobscript_gpu_example1.sh

cd ../example2
sbatch jobscript_gpu_example2.sh
```

Monitor jobs and inspect logs:

```bash
squeue -u "$USER"
cat job_hmhadamard_gpu_<jobid>.out
cat job_hmhadamard_gpu_<jobid>.err
```

## CPU Fallback On Other LRZ Machines

Use this path when <private-cluster>/<gpu-node> is not reachable or when attendees need a quick sanity check before GPU/QPU work:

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

Or submit small CPU jobs to the partition assigned by LRZ:

```bash
sbatch -p <cpu_partition> --time=00:10:00 --wrap='cd ~/isc26_tutorial/II_LRZ-HPCQC/example1 && MPLBACKEND=Agg ~/isc26_py311/bin/python hmatrix_superposition.py'
sbatch -p <cpu_partition> --time=00:15:00 --wrap='cd ~/isc26_tutorial/II_LRZ-HPCQC/example2 && MPLBACKEND=Agg ~/isc26_py311/bin/python hybrid_qnn.py'
```

Replace `<cpu_partition>` with the partition shown by `sinfo` or provided by LRZ.

## IQM Authentication

For QPU runs, export the tutorial-issued IQM token before submitting jobs:

```bash
export IQM_TOKEN="<tutorial-token>"
```

`sbatch` inherits exported variables from the submitting shell. Do not echo the token into logs. Do not commit token files.

## Troubleshooting

**`uv: command not found`**

Run the install command from the setup section and reload your shell with `source "$HOME/.local/bin/env"`.

**Generated script is missing**

Run the `python -m nbconvert` commands in this README before calling `sbatch`.

**401 Unauthorized from IQM**

Confirm that `IQM_TOKEN` is set in the shell that submits the job and that the endpoint is reachable from the selected LRZ node.

**Job remains pending**

Check `squeue -u "$USER"` and `sinfo`. <private-cluster>/<gpu-node> nodes may be unavailable during maintenance or migrations.

**No GPU detected**

You are probably on a CPU-only node or partition. Use the CPU fallback path, or move to the <gpu-node>/GPU partition assigned for the tutorial.
