#!/usr/bin/env python3

import argparse
import time

import numpy as np
import pandas as pd

import cupy as cp
from cupyx.scipy.sparse import csr_matrix
from cupyx.scipy.sparse.linalg import eigsh


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run GPU-accelerated CSR post-processing for sampled QSCI bitstrings."
    )

    parser.add_argument(
        "--counts-csv",
        required=True,
        help="Input CSV with columns: k, bitstring, count.",
    )

    parser.add_argument(
        "--hamiltonian-csv",
        required=True,
        help="Input Hamiltonian CSV with columns: pauli_word, coeff.",
    )

    parser.add_argument(
        "--output-csv",
        required=True,
        help="Output CSV for sampled-subspace energies.",
    )

    return parser.parse_args()


def get_basis_states_as_array(counts, num_qubits):
    """
    Convert sampled bitstrings into a binary array.

    Each row is one sampled computational-basis state.
    These states define the configuration subspace.
    """
    return np.array([
        list(map(int, str(bitstring).zfill(num_qubits)))
        for bitstring in counts.keys()
    ])


def projected_hamiltonian_coordinates(basis_states, pauli_words, coeffs):
    """
    Build sparse matrix coordinates for the projected Hamiltonian.

    We compute matrix elements

        H_ij = <b_i | H | b_j>,

    in the sampled bitstring basis. Each Pauli word maps one basis state
    to another basis state, up to a complex phase. We keep only those
    transformed states that are also present in the sampled subspace.
    """
    basis = cp.asarray(basis_states, dtype=cp.int8)
    coeffs = cp.asarray(coeffs, dtype=cp.complex128)

    n_basis, n_qubits = basis.shape
    n_terms = len(pauli_words)

    pauli_to_int = {"I": 0, "X": 1, "Y": 2, "Z": 3}
    paulis = cp.asarray(
        np.array([[pauli_to_int[p] for p in word] for word in pauli_words]),
        dtype=cp.int8,
    )

    states = basis[:, None, :]
    ops = paulis[None, :, :]

    flip_mask = (ops == 1) | (ops == 2)
    transformed = cp.where(flip_mask, 1 - states, states)

    y_mask = ops == 2
    z_mask = ops == 3

    n_y_on_0 = cp.sum(y_mask & (states == 0), axis=2)
    n_y_on_1 = cp.sum(y_mask & (states == 1), axis=2)
    n_z_on_1 = cp.sum(z_mask & (states == 1), axis=2)

    phase_index = (n_y_on_0 - n_y_on_1 + 2 * n_z_on_1) % 4
    phase_lookup = cp.asarray([1, 1j, -1, -1j], dtype=cp.complex128)

    vals_all = coeffs[None, :] * phase_lookup[phase_index]

    powers = cp.asarray(1 << np.arange(n_qubits - 1, -1, -1), dtype=cp.int64)

    basis_ints = basis.astype(cp.int64) @ powers
    transformed_ints = transformed.astype(cp.int64) @ powers

    order = cp.argsort(basis_ints)
    sorted_basis = basis_ints[order]

    transformed_flat = transformed_ints.ravel()
    positions = cp.searchsorted(sorted_basis, transformed_flat)

    in_bounds = positions < n_basis
    positions_clipped = cp.minimum(positions, n_basis - 1)
    found = in_bounds & (sorted_basis[positions_clipped] == transformed_flat)

    rows = order[positions_clipped][found]
    cols = cp.repeat(cp.arange(n_basis), n_terms)[found]
    vals = vals_all.ravel()[found]

    return rows, cols, vals


def to_real_csr(H):
    """
    Convert a complex CuPy CSR matrix to real CSR.

    The projected molecular Hamiltonian should be real after all Pauli
    contributions are combined. CuPy sparse matrices do not expose H.real,
    so we rebuild the CSR matrix from the real part of the stored data.
    """
    max_imag = float(cp.max(cp.abs(cp.imag(H.data))).get()) if H.nnz > 0 else 0.0

    if max_imag > 1e-10:
        print(f"Warning: max imaginary matrix element = {max_imag:.3e}")

    return csr_matrix(
        (cp.real(H.data).astype(cp.float64), H.indices, H.indptr),
        shape=H.shape,
    )


def main():
    args = parse_args()

    counts_df = pd.read_csv(args.counts_csv, dtype={"bitstring": str})
    ham_df = pd.read_csv(args.hamiltonian_csv, dtype={"pauli_word": str})

    pauli_words = ham_df["pauli_word"].astype(str).tolist()
    coeffs = ham_df["coeff"].to_numpy(dtype=np.float64)

    num_qubits = len(pauli_words[0])

    energies = []

    for k in sorted(counts_df["k"].unique()):
        cumulative_counts = (
            counts_df[counts_df["k"] <= k]
            .groupby("bitstring")["count"]
            .sum()
            .to_dict()
        )

        basis_states = get_basis_states_as_array(cumulative_counts, num_qubits)
        dim = basis_states.shape[0]

        t0 = time.perf_counter()

        rows, cols, vals = projected_hamiltonian_coordinates(
            basis_states,
            pauli_words,
            coeffs,
        )

        H = csr_matrix(
            (vals, (rows, cols)),
            shape=(dim, dim),
        )

        H = to_real_csr(H)

        if dim == 1:
            e0 = float(cp.asnumpy(H[0, 0]))
        else:
            v0 = cp.random.random(dim, dtype=cp.float64)
            v0 = v0 / cp.linalg.norm(v0)

            e0 = eigsh(
                H,
                k=1,
                which="SA",
                v0=v0,
                return_eigenvectors=False,
            )[0]

            e0 = float(cp.asnumpy(e0))

        t1 = time.perf_counter()

        energies.append({
            "k": int(k),
            "n_bitstrings": int(dim),
            "energy": e0,
            "time_s": t1 - t0,
        })

        print(f"k={k:2d}  dim={dim:5d}  E={e0:.12f}  time={t1 - t0:.4f}s")

    energy_df = pd.DataFrame(energies)
    energy_df.to_csv(args.output_csv, index=False)

    print(f"Saved {args.output_csv}")


if __name__ == "__main__":
    main()