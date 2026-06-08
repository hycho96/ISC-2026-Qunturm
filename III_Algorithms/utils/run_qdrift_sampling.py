#!/usr/bin/env python3
"""
run_qdrift_sampling.py

Run qDRIFT/SKQD sampling with CUDA-Q on either
    - a GPU simulator target, or
    - an IQM Resonance QPU backend.

Reads:
    results/h2o_ham.csv
    results/h2o_refs.csv

Writes:
    results/qdrift_counts_*.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Run qDRIFT sampling with CUDA-Q.", allow_abbrev=False)
    p.add_argument("--ham-csv", default="results/h2o_ham.csv", help="Hamiltonian CSV")
    p.add_argument("--refs-csv", default="", help="Reference-state CSV, accepted for Slurm workflow compatibility")
    p.add_argument("--output-csv", required=True, help="Output counts CSV")
    p.add_argument("--num-electrons", type=int, default=10, help="Number of electrons / occupied spin orbitals")

    p.add_argument("--target", default="nvidia", choices=["qpp-cpu", "nvidia", "iqm"], help="CUDA-Q target")
    p.add_argument("--target-url", default="", help="IQM target URL")
    p.add_argument("--token-file", default=str(Path.home() / "iqm_token"), help="IQM token file")
    p.add_argument("--iqm-emulate", action="store_true", help="Use IQM emulation mode")

    p.add_argument("--shots", type=int, default=10000, help="Shots per circuit")
    p.add_argument("--evolution-time", "--t", dest="t", type=float, default=10.0, help="Base evolution time")
    p.add_argument("--n-samples", type=int, default=10, help="qDRIFT samples per circuit")
    p.add_argument("--kmax", type=int, default=10, help="Maximum time/Krylov index")
    p.add_argument("--only-off-diagonal", action="store_true", help="Tutorial mode: sample only X/Y-containing terms")
    p.add_argument("--seed", type=int, default=7, help="NumPy random seed")
    return p.parse_args()


def make_qdrift_kernel(nq, ne, words, coeffs, t, n_samples, only_off_diagonal=False):
    """
    Build one concrete qDRIFT circuit instance.

    qDRIFT samples Pauli words with probability proportional to |c_j| and
    inserts the corresponding Pauli rotations into a static CUDA-Q kernel.
    """
    import cudaq

    words = list(words)
    coeffs = np.asarray(coeffs, dtype=float)

    # Optional tutorial mode: keep only terms that can change measured bitstrings.
    if only_off_diagonal:
        keep = np.array([("X" in w) or ("Y" in w) for w in words])
        words = [w for w, m in zip(words, keep) if m]
        coeffs = coeffs[keep]

    kern = cudaq.make_kernel()
    q = kern.qalloc(nq)

    # Prepare closed-shell Hartree-Fock reference determinant.
    for i in range(ne):
        kern.x(q[i])

    # For k = 0, submit the actual HF-reference circuit.
    # Do not insert zero-angle Pauli rotations on real hardware.
    if t == 0:
        kern.mz(q)
        return kern

    probs = np.abs(coeffs) / np.sum(np.abs(coeffs))
    tau = np.sum(np.abs(coeffs)) * t / n_samples
    sample_ids = np.random.choice(len(words), n_samples, p=probs)

    for j in sample_ids:
        kern.exp_pauli(-np.sign(coeffs[j]) * tau, q, words[j])

    kern.mz(q)
    return kern


def configure_target(args):
    import cudaq

    if args.target == "qpp-cpu":
        cudaq.set_target("qpp-cpu")
        return

    if args.target == "nvidia":
        cudaq.set_target("nvidia")
        return

    if args.target == "iqm":
        if not args.target_url:
            raise ValueError("--target-url is required for --target iqm")

        token = Path(args.token_file).read_text().strip()
        os.environ["IQM_TOKEN"] = token

        if args.iqm_emulate:
            cudaq.set_target("iqm", emulate=True, url=args.target_url)
        else:
            cudaq.set_target("iqm", url=args.target_url)


def main():
    args = parse_args()
    # CUDA-Q also parses sys.argv at import time. Keep tutorial-specific flags
    # such as --t from being interpreted as CUDA-Q target options.
    sys.argv = [sys.argv[0]]
    np.random.seed(args.seed)

    import cudaq

    ham_df = pd.read_csv(args.ham_csv, dtype={"pauli_word": str})

    words = ham_df["pauli_word"].astype(str).tolist()
    coeffs = ham_df["coeff"].astype(float).tolist()

    nq = len(words[0])
    ne = args.num_electrons

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("qDRIFT/SKQD sampling")
    print(f"Target:             {args.target}")
    if args.target == "iqm":
        print(f"Target URL:         {args.target_url}")
        print(f"IQM emulation:      {args.iqm_emulate}")
    print(f"Hamiltonian:        {args.ham_csv}")
    print(f"Output:             {args.output_csv}")
    print(f"Qubits/electrons:   {nq}/{ne}")
    print(f"Pauli terms:        {len(words)}")
    print(f"shots={args.shots}, t={args.t}, n_samples={args.n_samples}, kmax={args.kmax}")
    print(f"only_off_diagonal:  {args.only_off_diagonal}")
    print("=" * 60)

    configure_target(args)

    rows = []
    t_wall = time.time()

    for k in range(args.kmax + 1):
        kern = make_qdrift_kernel(
            nq=nq,
            ne=ne,
            words=words,
            coeffs=coeffs,
            t=args.t * k,
            n_samples=args.n_samples,
            only_off_diagonal=args.only_off_diagonal,
        )

        t0 = time.perf_counter()
        result = cudaq.sample(kern, shots_count=args.shots)
        t1 = time.perf_counter()

        counts = dict(result.items())
        for bitstring, count in counts.items():
            rows.append({"k": k, "bitstring": str(bitstring).zfill(nq), "count": int(count)})

        print(f"k={k:2d}  unique={len(counts):5d}  time={t1 - t0:.2f}s")

    pd.DataFrame(rows).to_csv(args.output_csv, index=False)

    print("=" * 60)
    print(f"Saved {args.output_csv}")
    print(f"Wall time: {time.time() - t_wall:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
