from __future__ import annotations
import argparse
import math, time
from typing import Literal

import cudaq
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from cudaq import spin
from torch.autograd import Function

matplotlib.use("Agg")

# ------------------------------------
# Arguments
# ------------------------------------

parser = argparse.ArgumentParser(description="Hybrid PyTorch + CUDA-Q QNN")
# Dataset
parser.add_argument("--points",    type=int,   default=96,                  help="Number of training points")
parser.add_argument("--target",    type=str,   default="hard",              choices=["hard", "sine"], help="Target function")
# Training
parser.add_argument("--epochs",    type=int,   default=10,                  help="Training epochs")
parser.add_argument("--lr",        type=float, default=0.035,               help="AdamW learning rate")
# Model
parser.add_argument("--hidden",    type=int,   default=16,                  help="Hidden units in classical encoder")
parser.add_argument("--qubits",    type=int,   default=3,                   help="Number of qubits (>=2)")
# Quantum simulation
parser.add_argument("--shots",     type=int,   default=250,                 help="Shots per cudaq.observe() call")
parser.add_argument("--gradient",  type=str,   default="parameter-shift",   choices=["parameter-shift", "finite-difference"], help="Gradient rule")
# Hardware
parser.add_argument("--device",    type=str,   default="auto",              choices=["auto", "cpu", "cuda"],                  help="PyTorch device")
parser.add_argument("--cudaq-target", type=str, default="auto",             choices=["auto", "qpp-cpu", "nvidia", "nvidia-fp64"], help="CUDA-Q target")
# Reproducibility
parser.add_argument("--seed",      type=int,   default=7,                   help="Random seed")

args = parser.parse_args()

# ------------------------------------
# Configuration
# ------------------------------------

POINTS          = args.points
TARGET_FUNCTION = args.target
EPOCHS          = args.epochs
LR              = args.lr
WEIGHT_DECAY    = 0.0
HIDDEN          = args.hidden
QUBITS          = args.qubits
SHOTS           = args.shots
GRADIENT_RULE   = args.gradient
SHIFT           = math.pi / 2
FD_EPSILON      = 1e-3
DEVICE          = args.device
CUDAQ_TARGET    = args.cudaq_target
SEED_TORCH      = args.seed
SEED_CUDAQ      = args.seed + 4

# ------------------------------------
# Runtime setup 
# ------------------------------------

torch.manual_seed(SEED_TORCH)
np.random.seed(SEED_TORCH)
cudaq.set_random_seed(SEED_CUDAQ)

if DEVICE == "auto":
    torch_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
elif DEVICE == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError("DEVICE='cuda' requested but torch.cuda.is_available() is False.")
    torch_device = torch.device("cuda:0")
else:
    torch_device = torch.device("cpu")

if CUDAQ_TARGET == "auto":
    if cudaq.num_available_gpus() > 0 and cudaq.has_target("nvidia"):
        cudaq.set_target("nvidia")
        cudaq_target_name = "nvidia"
    else:
        cudaq.set_target("qpp-cpu")
        cudaq_target_name = "qpp-cpu"
else:
    cudaq.set_target(CUDAQ_TARGET)
    cudaq_target_name = CUDAQ_TARGET

print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()}")
print(f"CUDA-Q version  : {cudaq.__version__}")
print(f"PyTorch device  : {torch_device}")
print(f"CUDA-Q target   : {cudaq_target_name}")

# ------------------------------------
# Dataset
# ------------------------------------

x = torch.linspace(-math.pi, math.pi, POINTS, device=torch_device).reshape(-1, 1)
if TARGET_FUNCTION == "hard":
    y = torch.sin(x) + 0.3 * torch.cos(3.0 * x)
else:
    y = torch.sin(x)

# ------------------------------------
# Model
# ------------------------------------

class QuantumCircuitRunner:
    def __init__(self, qubits: int, device: torch.device,
                 gradient_rule: str, shift: float,
                 finite_diff_epsilon: float, shots: int):
        if qubits < 2:
            raise ValueError("Use at least 2 qubits to include entanglement.")
        self.qubits = qubits
        self.device = device
        self.gradient_rule = gradient_rule
        self.shift = finite_diff_epsilon if gradient_rule == "finite-difference" else shift
        self.shots = shots

        self.hamiltonian = spin.z(0)
        for i in range(1, qubits):
            self.hamiltonian = self.hamiltonian + spin.z(i)

        @cudaq.kernel
        def kernel(theta: np.ndarray):
            q = cudaq.qvector(qubits)
            for i in range(qubits):
                ry(theta[i], q[i])
            for i in range(qubits - 1):
                x.ctrl(q[i], q[i + 1])
            x.ctrl(q[qubits - 1], q[0])
            offset = qubits
            for i in range(qubits):
                rz(theta[offset + i], q[i])
            offset += qubits
            for i in range(qubits):
                rx(theta[offset + i], q[i])
            for i in range(qubits - 1):
                x.ctrl(q[i], q[i + 1])

        self.kernel = kernel

    @property
    def parameter_count(self):         return 3 * self.qubits
    @property
    def classical_feature_count(self): return self.qubits
    @property
    def trainable_quantum_count(self): return 2 * self.qubits

    def run(self, theta: torch.Tensor) -> torch.Tensor:
        theta_np = theta.detach().to("cpu", dtype=torch.float64).numpy()
        results = cudaq.observe(self.kernel, self.hamiltonian, theta_np,
                                shots_count=self.shots)
        if isinstance(results, list):
            values = [r.expectation() / self.qubits for r in results]
        else:
            values = [results.expectation() / self.qubits]
        return torch.tensor(values, dtype=theta.dtype, device=self.device)


class QuantumExpectation(Function):
    @staticmethod
    def forward(ctx, theta: torch.Tensor,
                quantum_circuit: QuantumCircuitRunner) -> torch.Tensor:
        expectation = quantum_circuit.run(theta).reshape(-1, 1)
        ctx.quantum_circuit = quantum_circuit
        ctx.save_for_backward(theta)
        return expectation

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (theta,) = ctx.saved_tensors
        qc = ctx.quantum_circuit
        grad_theta = torch.zeros_like(theta)
        for i in range(theta.shape[1]):
            t_plus  = theta.clone(); t_plus[:, i]  += qc.shift
            t_minus = theta.clone(); t_minus[:, i] -= qc.shift
            e_plus  = qc.run(t_plus)
            e_minus = qc.run(t_minus)
            if qc.gradient_rule == "parameter-shift":
                derivative = 0.5 * (e_plus - e_minus)
            else:
                derivative = (e_plus - e_minus) / (2.0 * qc.shift)
            grad_theta[:, i] = grad_output.reshape(-1) * derivative
        return grad_theta, None


class QuantumLayer(nn.Module):
    def __init__(self, runner: QuantumCircuitRunner):
        super().__init__()
        self.runner = runner
        self.quantum_weights = nn.Parameter(
            0.10 * torch.randn(runner.trainable_quantum_count, dtype=torch.float32)
        )

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        batch = encoded.shape[0]
        weights = self.quantum_weights.to(encoded.device).expand(batch, -1)
        theta = torch.cat([encoded, weights], dim=1)
        return QuantumExpectation.apply(theta, self.runner)


class HybridSineQNN(nn.Module):
    def __init__(self, runner: QuantumCircuitRunner, hidden: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, runner.classical_feature_count),
        )
        self.quantum = QuantumLayer(runner)
        self.head = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.quantum(self.encoder(x)))

# ------------------------------------
# Instantiate
# ------------------------------------

runner = QuantumCircuitRunner(
    qubits=QUBITS,
    device=torch_device,
    gradient_rule=GRADIENT_RULE,
    shift=SHIFT,
    finite_diff_epsilon=FD_EPSILON,
    shots=SHOTS,
)
model = HybridSineQNN(runner, hidden=HIDDEN).to(torch_device)

classical_params = sum(p.numel() for p in model.encoder.parameters()) + \
                   sum(p.numel() for p in model.head.parameters())
quantum_params   = model.quantum.quantum_weights.numel()
print(f"\nTotal params : {classical_params + quantum_params}  "
      f"({classical_params} classical + {quantum_params} quantum)")
print(f"Shots / call : {SHOTS:,}  (shot noise σ ≈ {1/math.sqrt(SHOTS):.4f})")

# ------------------------------------
# Training
# ------------------------------------

optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn   = nn.MSELoss()
losses: list[float] = []

print_every = max(1, EPOCHS // 10)
t0 = time.perf_counter()

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    pred = model(x)
    loss = loss_fn(pred, y)
    loss.backward()
    optimizer.step()
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    losses.append(float(loss.detach().cpu()))
    if epoch == 0 or (epoch + 1) % print_every == 0:
        elapsed = time.perf_counter() - t0
        print(f"Epoch {epoch+1:4d}/{EPOCHS}  |  MSE = {losses[-1]:.6f}  |  elapsed = {elapsed:.1f}s")

total_time = time.perf_counter() - t0
print(f"\nTraining complete in {total_time:.1f}s  ({total_time/EPOCHS:.2f}s/epoch)")

model.eval()
with torch.no_grad():
    final_pred = model(x)
    final_mse  = loss_fn(final_pred, y).item()
print(f"Final MSE : {final_mse:.8f}")

# ------------------------------------
# Plot results 
# ------------------------------------

x_np    = x.detach().cpu().numpy().reshape(-1)
y_np    = y.detach().cpu().numpy().reshape(-1)
pred_np = final_pred.detach().cpu().numpy().reshape(-1)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].plot(x_np, y_np,    label="Target",     color="steelblue", lw=2)
axes[0].plot(x_np, pred_np, label="QNN output", color="tomato",    lw=2, linestyle="--")
axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
axes[0].set_title(f"Function fit  (shots={SHOTS:,})")
axes[0].legend()

axes[1].plot(losses, color="darkorange", lw=1.5)
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MSE")
axes[1].set_title(f"Training loss  (final MSE = {final_mse:.5f})")
axes[1].set_yscale("log")

plt.suptitle(
    f"Hybrid PyTorch + CUDA-Q QNN  |  {QUBITS} qubits  |  {SHOTS:,} shots  |  {EPOCHS} epochs",
    fontsize=11, y=1.02,
)
plt.tight_layout()
plt.savefig("hybrid_qnn_results.png", dpi=160, bbox_inches="tight")
print("Plot saved to hybrid_qnn_results.png")