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

The tutorial materials are provided at `~/HPCQC/isc26_tutorial/` on the <gpu-node> node. Navigate to the `II_LRZ-HPCQC/` directory and sync the environment:

```bash
cd ~/HPCQC/isc26_tutorial/II_LRZ-HPCQC/
uv sync
```

This creates a `.venv/` folder with all pinned dependencies from `uv.lock`. `uv run` in the SLURM job scripts automatically picks up this environment — no manual activation needed.

---

## 4. Set Up the IQM Authentication Token

> **Running on Google Colab instead?** Skip this step — the notebooks read the token from Colab's built-in Secrets panel (🔑 icon in the left sidebar). Instructions are in section 3 of each notebook.

You will receive an IQM access token for the tutorial session. Export it as an environment variable in your shell session:

```bash
export IQM_TOKEN="<your-token-here>"
```

`sbatch` inherits exported variables from the submitting shell, so the token is available to the job without any extra steps.

---

## 5. Select the QPU Backend

The scripts default to `DEVICE = "auto"` (CPU or GPU). To run on the real IQM QPU, open the script and set:

```python
DEVICE = "qpu"
```


---

## 6. Submit Jobs via SLURM

From inside `example1/`:

```bash
cd example1/
sbatch jobscript_gpu_example1.sh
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
Then the Python script can be regenerated with:

```bash
uv run jupyter nbconvert --to script example1/hmatrix_superposition.ipynb --output-dir example1/
uv run jupyter nbconvert --to script example2/hybrid_qnn.ipynb --output-dir example2/
```

Run these from inside `II_LRZ-HPCQC/`. `nbconvert` is listed in `pyproject.toml` and is available after `uv sync`.

---

## Troubleshooting

**`uv: command not found`**
- Run the install command from Step 2 and reload your shell: `source $HOME/.local/bin/env`

**401 Unauthorized from IQM server**
- Check that `IQM_TOKEN` is exported in your current shell: `echo $IQM_TOKEN`
- Make sure you exported it *before* running `sbatch` (re-export and resubmit if needed)

**`.venv` not found in job**
- Make sure `uv sync` was run from `II_LRZ-HPCQC/` before submitting the job

**Job runs on CPU/GPU instead of QPU**
- Check that `DEVICE = "qpu"` is set in the script (Step 5)
