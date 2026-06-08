# Legacy IQM Connectivity Checks

The `tests/` directory contains small Qiskit and CUDA-Q jobs for checking IQM connectivity from LRZ <private-cluster>/<gpu-node>. These are lower-level connectivity checks, not the main attendee tutorial path.

Do not commit token files, token fragments, or job logs. The example scripts print only `Token loaded`; keep it that way.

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

- <private-cluster>/<gpu-node> access is available.
- The `<gpu-node>` Slurm partition exists and is accepting jobs.
- IQM endpoints are reachable from the selected node.
- A tutorial-issued IQM token is available.
- A Python environment named `cudaq-gpu-env` exists, or the job scripts are edited for the environment assigned to the tutorial.

If any of these are not true, use the CPU smoke paths documented in the top-level README and module READMEs.

## Environment Setup

The historical setup used Miniconda in `$HOME/conda/x86_64`:

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda_install.sh
bash ~/miniconda_install.sh -b -p ~/conda/x86_64
rm ~/miniconda_install.sh

~/conda/x86_64/bin/conda init bash
source ~/.bashrc
conda create -y -n cudaq-gpu-env python=3.11
conda activate cudaq-gpu-env
```

Then install dependencies:

```bash
cd ~/isc26_tutorial/tests
python -m pip install -r requirements.txt
```

The pinned `requirements.txt` is heavy and may be brittle on non-LRZ machines because it includes GPU/CUDA packages. Prefer validating it on the assigned LRZ node.

## Token Files

The current scripts expect token files one directory above each backend-specific script:

```bash
cd ~/isc26_tutorial/tests
printf '%s' '<eqe-token>' > .iqmclient_eqe1_token
printf '%s' '<qexa-token>' > .iqmclient_qexa_token
chmod 600 .iqmclient_*_token
```

These files are gitignored. Do not use `echo` if it risks adding accidental whitespace; `printf '%s'` is safer.

## Submit Jobs

Submit from inside the backend-specific directory:

```bash
cd ~/isc26_tutorial/tests/qiskit_iqm_eqe54qubit
sbatch jobscript_qiskit_iqm_eqe54qubit_example.cmd

cd ../qiskit_iqm_qexa20qubit
sbatch jobscript_qiskit_iqm_qexa20qubit_example.cmd

cd ../cudaq_iqm_eqe54qubit
sbatch jobscript_cudaq_iqm_eqe54qubit.cmd

cd ../cudaq_iqm_qexa20qubit
sbatch jobscript_cudaq_iqm_qexa20qubit.cmd
```

Monitor jobs:

```bash
squeue -u "$USER"
```

Slurm writes `*.out` and `*.err` files in the submit directory. Those logs are gitignored and should stay local.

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

**`conda: command not found` in Slurm**

The job scripts source `~/export_conda_env.sh`. Create it if you use the historical Miniconda layout:

```bash
cat > ~/export_conda_env.sh << 'EOF'
export PATH="$HOME/conda/x86_64/bin:$PATH"
source "$HOME/conda/x86_64/etc/profile.d/conda.sh"
EOF
```

**Partition unavailable**

Replace `#SBATCH -p <gpu-node>` with the partition LRZ assigns for the tutorial, or run the CPU smoke tests outside this directory.
