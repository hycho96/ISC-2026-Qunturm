#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate the toy H2O Hamiltonian for the ISC 2026 tutorial."
    )

    parser.add_argument(
        "--hamiltonian-csv",
        default="results/h2o_ham.csv",
        help="Output CSV for Pauli words and coefficients.",
    )

    parser.add_argument(
        "--refs-csv",
        default="results/h2o_refs.csv",
        help="Output CSV for reference energies and metadata.",
    )

    parser.add_argument(
        "--stretch-factor",
        type=float,
        default=2.0,
        help="Stretch factor for one O-H bond.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    hamiltonian_path = Path(args.hamiltonian_csv)
    refs_path = Path(args.refs_csv)

    hamiltonian_path.parent.mkdir(parents=True, exist_ok=True)
    refs_path.parent.mkdir(parents=True, exist_ok=True)

    from openfermion import MolecularData, get_fermion_operator, jordan_wigner
    from openfermionpyscf import run_pyscf

    # Toy water geometry with one stretched O-H bond.
    s = args.stretch_factor

    geometry = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (s * 0.958, 0.0, 0.0)),
        ("H", (-0.2399, 0.9272, 0.0)),
    ]

    molecule = MolecularData(
        geometry=geometry,
        basis="sto-3g",
        multiplicity=1,
        charge=0,
    )

    molecule = run_pyscf(
        molecule,
        run_scf=True,
        run_fci=True,
    )

    H_fermion = get_fermion_operator(molecule.get_molecular_hamiltonian())
    H_qubit = jordan_wigner(H_fermion)

    rows = []

    for term, coeff in H_qubit.terms.items():
        pauli_word = ["I"] * molecule.n_qubits

        for qubit_index, pauli_label in term:
            pauli_word[qubit_index] = pauli_label

        if abs(np.imag(coeff)) > 1e-12:
            raise ValueError(f"Unexpected imaginary coefficient: {coeff}")

        rows.append({
            "pauli_word": "".join(pauli_word),
            "coeff": float(np.real(coeff)),
        })

    pd.DataFrame(rows).to_csv(hamiltonian_path, index=False)

    hf_bitstring = "".join(
        "1" if i < molecule.n_electrons else "0"
        for i in range(molecule.n_qubits)
    )

    refs = {
        "num_qubits": int(molecule.n_qubits),
        "num_electrons": int(molecule.n_electrons),
        "hf_bitstring": hf_bitstring,
        "hf_energy": float(molecule.hf_energy),
        "fci_energy": float(molecule.fci_energy),
    }

    pd.DataFrame([refs]).to_csv(refs_path, index=False)

    print(f"E_HF                  :  {molecule.hf_energy:.8f}")
    print(f"E_FCI                 :  {molecule.fci_energy:.8f}")
    print(f"E_corr = E_FCI - E_HF :  {molecule.fci_energy - molecule.hf_energy}")
    print(f"qubits                :  {molecule.n_qubits}")
    print(f"electrons             :  {molecule.n_electrons}")
    print(f"Total Pauli terms     :  {len(rows)}")
    print("")
    print(f"HF bitstring          :  {hf_bitstring}")
    print(f"Saved {hamiltonian_path}")
    print(f"Saved {refs_path}")


if __name__ == "__main__":
    main()