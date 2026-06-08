# QEC Workflow Notes

This directory contains the QEC tutorial notebook, supporting images, and a standalone CUDA-Q script.

Do not commit IQM tokens, LRZ credentials, or output logs that include private access information.

## Files

| File | Purpose |
| --- | --- |
| `ISC_QEC.ipynb` | Main notebook for the QEC tutorial. |
| `experiment_442.py` | Standalone CUDA-Q memory experiment. |
| `AliceAndBob*.jpg` | Images used by the notebook. |

## CPU Smoke Test

Run the standalone script in CPU-only mode first:

```bash
python experiment_442.py --cpu-only
```

This runs the `qpp-cpu` simulation section and exits before the IQM/QPU section. It is the recommended attendee checkpoint when QPU credentials or <private-cluster>/<gpu-node> access are not ready yet.

You can reduce runtime with:

```bash
python experiment_442.py --cpu-only --shots 100
```

## QPU Run

For a QPU run, set the token in the environment and provide the endpoint assigned for the tutorial:

```bash
export IQM_TOKEN="<tutorial-token>"
export IQM_TARGET_URL="<tutorial-iqm-endpoint>"
python experiment_442.py --target-url "$IQM_TARGET_URL"
```

If `IQM_TOKEN` is not set, the script prompts interactively. Pressing Enter skips the QPU section rather than failing with an authentication error.

## Notebook Gaps

- The notebook currently mixes CPU, QPU, and package-dependent cells. Ask attendees to run the CPU cells first and only run QPU cells after the token and endpoint are confirmed.
- Later notebook sections may require `cudaq-qec`. Installing it can pull in a large CUDA stack, so validate this on the assigned LRZ node before the tutorial.
- Clear notebook outputs before publishing if they contain connection errors, local paths, or any private access information.

## Known Access Dependencies

- QPU cells require a valid IQM token and an IQM endpoint reachable from the selected LRZ node.
- <private-cluster>/<gpu-node> availability should be checked before the session. If unavailable, use `--cpu-only` for the live dry run.
