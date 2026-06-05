# Hands-on Examples on HPCQC system at LRZ (<gpu-node> CPU + NVIDIA GPU + IQM QPU)

This guide walks through everything needed to run the example scripts on LRZ <private-cluster>: SSH access, environment setup with `uv`, and submitting SLURM jobs.

---

## 1. SSH Access to <gpu-node> Node (<gpu-node-family>)

<gpu-node> nodes at LRZ have tight integration with the IQM QPU server.

```bash
ssh <gpu-node> -J <username>@<lrz-cluster-gateway>
```

> All subsequent steps are run on `<gpu-node>`.

---

## 2. Install uv

If `uv` is not already available on the node:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

---

## 3. Set Up the Python Environment

Navigate to the `II_LRZ-HPCQC/` directory and sync the environment:

```bash
cd ~/HPCQC/isc26_tutorial/II_LRZ-HPCQC/
uv sync
```

This creates a `.venv/` folder with all pinned dependencies from `uv.lock`. The SLURM job scripts activate this environment automatically.

---

## 4. Set Up the IQM Authentication Token

You will receive an IQM access token for the tutorial session. Save it to a file:

```bash
echo "<your-token-here>" > .iqmclient_token
chmod 600 .iqmclient_token
```

---

## 5. Submit Jobs via SLURM

From inside `example1/`:

```bash
cd example1/
sbatch jobscript_gpu_example1.cmd
```

Monitor job status:

```bash
squeue -u $USER
```

Check output logs once the job finishes:

```bash
cat job_hmhadamard_gpu_<jobid>.out
cat job_hmhadamard_gpu_<jobid>.err
```

---

## For Developers — Regenerating the Python Script

All changes must be made in `example1/hmatrix_superposition.ipynb` and `example2/hybrid_qnn.ipynb`. 
Then the python script can be generated with:

```bash
cd II_LRZ-HPCQC/
uv sync
uv run jupyter nbconvert --to script example1/hmatrix_superposition.ipynb --output-dir example1/
uv run jupyter nbconvert --to script example2/hybrid_qnn.ipynb --output-dir example2/
```

Run this from inside `II_LRZ-HPCQC/`. `nbconvert` is listed in `pyproject.toml` and is available after `uv sync`.

---

## Troubleshooting

**`uv: command not found`**
- Run the install command from Step 2 and reload your shell: `source $HOME/.local/bin/env`

**401 Unauthorized from IQM server**
- Check the token file has no trailing whitespace: `cat -A .iqmclient_token` (no `$` on a line by itself after the token)

**`.venv` not found in job**
- Make sure `uv sync` was run from `II_LRZ-HPCQC/` before submitting the job
