# Accelerated Quantum Supercomputing
## A Hands-On Tutorial on Quantum-Classical Hybrid Workflows Executed on QPUs and GPUs

> **ISC High Performance 2026 Tutorial**

---

## Overview

This tutorial introduces participants to quantum-classical hybrid computing at supercomputing scale. Using [CUDA-Q](https://developer.nvidia.com/cuda-q) — NVIDIA's open-source SDK that unifies CPU, GPU, and QPU programming — attendees will go from a `pip install` to deploying real workloads on IQM quantum processors and NVIDIA GPU nodes hosted at LRZ.

The tutorial is organized around two cutting-edge quantum algorithms chosen to reflect the needs of the HPC and AI communities:

| Algorithm | Domain | Hardware target |
|-----------|--------|-----------------|
| **Sample-Based Krylov Quantum Diagonalization (SKQD)** | Quantum chemistry / HPC | QPU + multi-GPU |
| **Generative Quantum Eigensolver (GQE)** | AI + quantum | GPU-accelerated AI + QPU |

Alongside algorithm workflows, participants will learn about the current challenges in scaling quantum hardware and how **Quantum Error Mitigation (QEM)** and **Quantum Error Correction (QEC)** are used to address them on superconducting devices.

---

## Learning Objectives

By the end of this tutorial, participants will be able to:

- Write and run quantum programs using the **CUDA-Q Python API**
- Target real **IQM QPUs** and **NVIDIA GPUs** from a unified programming model
- Scale quantum-classical workflows from a laptop to **multi-GPU, multi-node** HPC systems
- Implement and compare common **QEM** techniques (e.g., zero-noise extrapolation, measurement error mitigation)
- Understand the foundations of **QEC** for superconducting qubits and run GPU-accelerated decoding of quantum measurements
- Build end-to-end hybrid workflows for **SKQD** and **GQE**

---

## Prerequisites

| Category | Requirement |
|----------|-------------|
| Programming | Basic Python (NumPy, loops, functions) |
| Quantum | Familiarity with qubits, gates, and circuits (beginner level is fine) |
| HPC | No prior HPC experience required |
| Hardware access | LRZ account credentials (provided on the day) |

---

## System Access

Participants will be given access to LRZ resources for the duration of the tutorial.

- [hpcqc_system_access/](hpcqc_system_access/) — Instructions for logging in, setting up your environment, and connecting to the IQM QPU endpoints at LRZ.

> Detailed step-by-step instructions will be distributed during the session. If you are preparing in advance, see the setup section below.

---

## Repository Structure

```
isc26_tutorial/
├── README.md                    # This file
├── hpcqc_system_access/         # Login and environment setup guides
├── notebooks/                   # Jupyter notebooks for each module (coming soon)
│   ├── 01_cudaq_basics/
│   ├── 02_hpc_scaling/
│   ├── 03_skqd/
│   ├── 04_gqe/
│   └── 05_qem_qec/
└── examples/                    # Standalone runnable scripts
    └── cudaq_iqm_device.py      # Minimal example: circuit on an IQM QPU via CUDA-Q
```

---

## Tutorial Modules

### Module 1 — CUDA-Q Basics

- Installing CUDA-Q (`pip install cuda-quantum`)
- Kernels, qubits, and measurements in the Python API
- Simulating circuits locally (CPU/GPU state-vector and tensor-network backends)
- Submitting your first job to the IQM QPU at LRZ

### Module 2 — Scaling to HPC

- The CUDA-Q execution model: targets and platforms
- Running on a single GPU node
- Multi-GPU parallelism with `cudaq.par()`
- Multi-node MPI-based distribution

### Module 3 — Sample-Based Krylov Quantum Diagonalization (SKQD)

- Background: Krylov subspace methods in quantum chemistry
- Circuit construction for SKQD
- Collecting samples on QPU and GPU simultaneously
- Post-processing overlaps and building the effective Hamiltonian
- End-to-end workflow: QPU + multi-GPU compute

### Module 4 — Generative Quantum Eigensolver (GQE)

- Background: variational quantum eigensolvers meet generative AI
- Training a generative model (transformer-based) to propose quantum circuits
- GPU-accelerated training loop
- Evaluating candidate circuits on the IQM QPU
- Comparing GQE and SKQD on benchmark problems

### Module 5 — Quantum Error Mitigation & Correction

- Why noise matters: T1, T2, gate fidelity on superconducting qubits
- **QEM techniques** in practice:
  - Measurement error mitigation (matrix inversion / CTMP)
  - Zero-noise extrapolation (ZNE)
  - Probabilistic error cancellation (PEC)
- **QEC fundamentals** for superconducting devices:
  - Stabilizer codes (surface code overview)
  - Syndrome extraction circuits
- **GPU-accelerated decoding**: running a minimum-weight perfect matching (MWPM) decoder on GPU
- Integrating error mitigation into SKQD and GQE workflows

---

## Quick Start (Local Simulation)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. Install CUDA-Q (CPU simulator, no GPU required for local testing)
pip install cuda-quantum

# 3. Run the introductory QPU example (targets simulator by default)
python examples/cudaq_iqm_device.py
```

To target a real IQM QPU or an NVIDIA GPU backend, follow the environment setup guide in [hpcqc_system_access/](hpcqc_system_access/).

---

## Hardware Infrastructure

| Resource | Details |
|----------|---------|
| **QPU** | IQM quantum processor hosted at LRZ |
| **GPU nodes** | NVIDIA GPU partition at LRZ SuperMUC-NG / system TBD |
| **Connectivity** | Accessible via LRZ login nodes (SSH + Jupyter) |

---

## Key References

- CUDA-Q documentation: https://nvidia.github.io/cuda-quantum/
- CUDA-Q GitHub: https://github.com/NVIDIA/cuda-quantum
- IQM Quantum Computers: https://meetiqm.com/
- LRZ Quantum Computing: https://www.lrz.de/services/compute/quantum/
- SKQD paper: *Sample-Based Krylov Quantum Diagonalization* — to be linked
- GQE paper: *Generative Quantum Eigensolver* — to be linked

---

## License

The tutorial material in this repository is released under the [Apache 2.0 License](LICENSE) unless otherwise noted.
