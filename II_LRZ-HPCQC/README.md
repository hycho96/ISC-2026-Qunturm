# Running Tests on LRZ <private-cluster> (<gpu-node> CPU + NVIDIA GPU + IQM QPU)

This guide walks through everything needed to run the example scripts on LRZ <private-cluster>: SSH access, Miniconda setup, conda environment creation, and submitting SLURM jobs that offload circuits to the IQM QPU.

---

## 1. SSH Access to <gpu-node> Node (<gpu-node-family>)

<gpu-node> nodes (part of the <private-cluster> system) have tight integration to the IQM QPU server (hosted at `<qpu-node>.<private-cluster>.lrz.de`).

```bash
# Log in to a <gpu-node> node jumping via the <private-cluster> login node
ssh <gpu-node> -J <username>@<lrz-cluster-gateway>
```

> All subsequent steps are run on `<gpu-node>`.

---

## 2. Install Miniconda Locally

Install Miniconda into your home directory — no admin rights needed.

```bash
# Download the Miniconda installer
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda_install.sh

# Install into ~/conda/x86_64/  (keep this path — job scripts expect it here)
bash ~/miniconda_install.sh -b -p ~/conda/x86_64

# Remove installer
rm ~/miniconda_install.sh
```

Initialize conda for your shell and reload:

```bash
~/conda/x86_64/bin/conda init bash
source ~/.bashrc
```

Create a helper script `~/export_conda_env.sh` that the SLURM job scripts source to activate conda:

```bash
cat > ~/export_conda_env.sh << 'EOF'
export PATH="$HOME/conda/x86_64/bin:$PATH"
source $HOME/conda/x86_64/etc/profile.d/conda.sh
EOF
```

---

## 3. Create the Conda Environment

```bash
# Create a Python 3.11 environment named cudaq-gpu-env
conda create -y -n cudaq-gpu-env python=3.11

# Activate it
conda activate cudaq-gpu-env
```

---

## 4. Install Required Packages

Install from the provided `requirements.txt`, which can be found at `tests/`:

```bash
pip install -r requirements.txt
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
sbatch jobscript_qiskit_iqm_example.cmd

# Submit the CUDA-Q + IQM job
sbatch jobscript_cudaq_iqm_example.cmd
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
| `jobscript_qiskit_iqm_example.cmd` | SLURM job script for the Qiskit example |
| `jobscript_cudaq_iqm_example.cmd` | SLURM job script for the CUDA-Q example |
| `requirements.txt` | Pinned Python dependencies |
| `.iqmclient_token` | IQM auth token — **not committed, gitignored** |

---

## Troubleshooting

**401 Unauthorized from IQM server**
- Check the token file exists and has no trailing whitespace: `cat -A .iqmclient_token` (should not show `$` on a line by itself after the token)
- For CUDA-Q scripts, the token must be set in the environment before `import cudaq` — the job scripts handle this automatically

**`conda: command not found` in SLURM job**
- Make sure `~/export_conda_env.sh` exists (see Step 2)
- The job scripts source this file to set up the conda PATH