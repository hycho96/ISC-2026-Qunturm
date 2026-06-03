"""
 K x K H-matrix via Hadamard tests · 1-D Transverse-Field Ising Model
====================================================================================

  H = -J Σ Z_i Z_{i+1}  -  g Σ X_i    (J=1, g=0.5, open boundary)

  K random computational basis states |ψₖ⟩ = |b₀b₁…b_{n-1}⟩ span a K x K sub-space.
  Each state is prepared by X gates on the qubits where bᵢ = 1.

  Every matrix element — diagonal and off-diagonal — uses the same
  Hadamard-test circuit:

        anc  |0⟩ ── H ──●──── ●──── ●──── H ── M
        reg  |0⟩        Uj   Pk   Ui†

        P(|0⟩) − P(|1⟩) = Re[ ⟨ψᵢ| Pₖ |ψⱼ⟩ ]

        H_ij = Σₖ cₖ · Re[ ⟨ψᵢ| Pₖ |ψⱼ⟩ ]

  All jobs are dispatched asynchronously — same code targets CPU, GPU, or QPU.

Usage
-----
  python 02_h_test.py --qubits 6
  python 02_h_test.py --qubits 20 --device gpu --states 4
"""

import argparse, sys, time
import numpy as np

# ── CLI ───────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="TFIM H-matrix via Hadamard tests")
parser.add_argument("--qubits", type=int, default=4,    help="Number of spin sites (default 4)")
parser.add_argument("--states", type=int, default=2,    help="Number of random basis states K (default 2)")
parser.add_argument("--device", choices=["cpu", "gpu", "auto"], default="auto")
args = parser.parse_args()

if args.states > 2 ** args.qubits:
    parser.error(f"--states cannot exceed 2^qubits = {2**args.qubits}")

N, K  = args.qubits, args.states
J, g  = 1.0, 0.5      # Ising coupling and transverse field
SHOTS = 200000        # shots per Hadamard-test job

def bar(s): print(f"\n{'─'*60}\n  {s}\n{'─'*60}")



bar("STEP 1 · Backend")

try:
    import cudaq
except ImportError:
    print("cudaq not installed — run: pip install cudaq"); sys.exit(1)

gpu_ok = cudaq.num_available_gpus() > 0 and cudaq.has_target("nvidia")

if   args.device == "gpu" and gpu_ok: cudaq.set_target("nvidia");  device = "GPU (nvidia)"
elif args.device == "gpu":            cudaq.set_target("qpp-cpu"); device = "CPU (fallback)"
elif args.device == "cpu":            cudaq.set_target("qpp-cpu"); device = "CPU (qpp-cpu)"
elif gpu_ok:                          cudaq.set_target("nvidia");  device = "GPU (nvidia)"
else:                                 cudaq.set_target("qpp-cpu"); device = "CPU (qpp-cpu)"

print(f"  device : {device}")
print(f"  qubits : {N}   states : {K}   shots/job : {SHOTS:,}")



bar("STEP 2 · Hamiltonian   H = -J Σ ZZ  - g Σ X")

ham = -J * cudaq.spin.z(0) * cudaq.spin.z(1)
for i in range(1, N - 1):
    ham += -J * cudaq.spin.z(i) * cudaq.spin.z(i + 1)
for i in range(N):
    ham += -g * cudaq.spin.x(i)

print(f"  {N-1} ZZ terms + {N} X terms = {ham.term_count} Pauli terms   (J={J}, g={g})")



bar("STEP 3 · Probe States")

rng, seen, states = np.random.default_rng(42), set(), []
while len(states) < K:
    raw = tuple(int(b) for b in rng.integers(0, 2, size=N))
    if raw not in seen:
        seen.add(raw)
        states.append([bool(b) for b in raw])

for k, bits in enumerate(states):
    print(f"  |ψ{k}⟩ = |{''.join('1' if b else '0' for b in bits)}⟩")



bar("STEP 4 · H_ij via Hadamard Tests")

@cudaq.kernel
def prep(n: int, bits: list[bool], q: cudaq.qview):
    """Prepare a computational basis state: X on qubit i wherever bits[i] is True."""
    for i in range(n):
        if bits[i]:
            x(q[i])

@cudaq.kernel
def ht_zz(n: int, bi: list[bool], bj: list[bool], p: int, q_: int):
    """Hadamard test for Re[ ⟨ψᵢ| Z_p Z_q |ψⱼ⟩ ]."""
    anc = cudaq.qubit()
    reg = cudaq.qvector(n)
    h(anc)
    cudaq.control(prep, anc, n, bj, reg)   # ctrl-Uj
    cz(anc, reg[p])                        # ctrl-Z_p
    cz(anc, reg[q_])                       # ctrl-Z_q
    cudaq.control(prep, anc, n, bi, reg)   # ctrl-Ui†  (X† = X)
    h(anc)
    mz(anc)

@cudaq.kernel
def ht_x(n: int, bi: list[bool], bj: list[bool], p: int):
    """Hadamard test for Re[ ⟨ψᵢ| X_p |ψⱼ⟩ ]."""
    anc = cudaq.qubit()
    reg = cudaq.qvector(n)
    h(anc)
    cudaq.control(prep, anc, n, bj, reg)   # ctrl-Uj
    cx(anc, reg[p])                        # ctrl-X_p
    cudaq.control(prep, anc, n, bi, reg)   # ctrl-Ui†
    h(anc)
    mz(anc)

qpu_count = cudaq.get_target().num_qpus()
H    = np.zeros((K, K))
t0   = time.perf_counter()
jobs = []   # (i, j, coefficient, async_future)
qid  = 0

for i in range(K):
    for j in range(K):
        bi, bj = states[i], states[j]
        for k in range(N - 1):                        # ZZ terms
            fut = cudaq.sample_async(ht_zz, N, bi, bj, k, k + 1,
                                     shots_count=SHOTS, qpu_id=qid % qpu_count)
            jobs.append((i, j, -J, fut)); qid += 1
        for k in range(N):                             # X terms
            fut = cudaq.sample_async(ht_x, N, bi, bj, k,
                                     shots_count=SHOTS, qpu_id=qid % qpu_count)
            jobs.append((i, j, -g, fut)); qid += 1

for i, j, c, fut in jobs:
    r  = fut.get()
    n0 = r['0'] if '0' in r else 0
    n1 = r['1'] if '1' in r else 0
    H[i, j] += c * (n0 - n1) / SHOTS

elapsed = time.perf_counter() - t0


bar("STEP 5 · Results")

header = "        " + "   ".join(f"ψ{j:<6}" for j in range(K))
print(f"  H matrix ({K}×{K}):\n\n  {header}")
for i in range(K):
    row = "   ".join(f"{H[i, j]:+.4f}" for j in range(K))
    print(f"  ψ{i}   {row}")
print(f"\n  {len(jobs)} async jobs · {elapsed*1e3:.0f} ms · {device} · {qpu_count} QPU(s)")
print()



bar("STEP 6 · Analytical Validation  (numpy reference)")

# For computational basis states the matrix elements are exact:
#
#   Diagonal  H_ii = -J Σ_{k} (-1)^{b_k + b_{k+1}}       (ZZ only; X gives 0)
#   Off-diag  H_ij = -g  if Hamming(ψᵢ, ψⱼ) = 1          (X flips one bit)
#             H_ij =  0  otherwise                          (orthogonal states)

H_ref = np.zeros((K, K))
for i in range(K):
    for j in range(K):
        bi, bj = states[i], states[j]
        if i == j:
            for k in range(N - 1):
                H_ref[i, i] += -J * (-1) ** (int(bi[k]) + int(bi[k + 1]))
        else:
            diffs = [k for k in range(N) if bi[k] != bj[k]]
            if len(diffs) == 1:
                H_ref[i, j] = -g

print(f"  Reference matrix ({K}×{K}):\n\n  {header}")
for i in range(K):
    row = "   ".join(f"{H_ref[i, j]:+.4f}" for j in range(K))
    print(f"  ψ{i}   {row}")

# Each H_ij is a sum of (N-1) ZZ terms (coeff J) and N X terms (coeff g).
# Variances add: σ²(H_ij) = [J²(N-1) + g²N] / shots
sigma   = np.sqrt((J**2 * (N - 1) + g**2 * N) / SHOTS)
tol     = 3.0 * sigma
err     = np.abs(H - H_ref)
max_err = err.max()
passed  = max_err < tol

print(f"\n  Max |error|  : {max_err:.4f}")
print(f"  Tolerance 3σ : {tol:.4f}  (σ = {sigma:.4f}, shots = {SHOTS:,})")
print(f"  Validation   : {'PASSED ✓' if passed else 'FAILED ✗  — check circuit or increase shots'}")
print()
