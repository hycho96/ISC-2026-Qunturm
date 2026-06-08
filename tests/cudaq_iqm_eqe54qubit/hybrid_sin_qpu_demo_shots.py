#!/usr/bin/env python3
"""
Hybrid PyTorch + CUDA-Q demo: learn a small periodic function with a quantum layer.
Shot-based expectation values — QPU-realistic measurement noise.

This is a compact teaching example for a simulated CPU/GPU + QPU workflow.
It does not download any dataset. Instead, it generates synthetic points from

    y = sin(x) + 0.3 cos(3x)

and trains a hybrid model:

    PyTorch classical encoder -> CUDA-Q quantum expectation -> PyTorch output head

The quantum layer is differentiable from PyTorch's perspective through a custom
``torch.autograd.Function`` that evaluates CUDA-Q expectation values in the
forward pass and uses the parameter-shift rule in the backward pass.

Unlike hybrid_sin_qpu_demo.py, expectation values are estimated from a finite
number of measurement shots (``--shots``) rather than from the exact statevector.
This introduces QPU-realistic shot noise into every gradient estimate and makes
the training curve noisier, especially at low shot counts.

Examples:
    # CPU PyTorch + CPU CUDA-Q simulator, 1024 shots per circuit call
    python hybrid_sin_qpu_demo_shots.py --device cpu --target qpp-cpu --epochs 80 --shots 1024 --plot

    # GPU PyTorch + GPU-accelerated CUDA-Q simulator, if available
    python hybrid_sin_qpu_demo_shots.py --device cuda --target nvidia --epochs 80 --shots 4096 --plot --benchmark

    # High shot count approaches statevector behaviour
    python hybrid_sin_qpu_demo_shots.py --shots 65536 --epochs 120

Dependencies:
    pip install cuda-quantum torch matplotlib numpy
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cudaq
from cudaq import spin
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Function


TargetFunction = Literal["hard", "sine"]
GradientRule = Literal["parameter-shift", "finite-difference"]


@dataclass(frozen=True)
class Config:
    points: int = 96
    epochs: int = 120
    hidden: int = 16
    qubits: int = 3
    learning_rate: float = 0.035
    weight_decay: float = 0.0
    target_function: TargetFunction = "hard"
    device: str = "auto"
    target: str = "auto"
    seed_torch: int = 7
    seed_cudaq: int = 11
    gradient_rule: GradientRule = "parameter-shift"
    shift: float = math.pi / 2
    finite_diff_epsilon: float = 1.0e-3
    shots: int = 1024
    benchmark: bool = False
    plot: bool = False
    output_dir: str = "./outputs_hybrid_shots"


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Train a small PyTorch + CUDA-Q hybrid model on a synthetic function (shot-based)."
    )
    parser.add_argument("--points", type=int, default=96, help="Number of generated training points.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden", type=int, default=16, help="Hidden units in the classical PyTorch encoder.")
    parser.add_argument("--qubits", type=int, default=3, help="Number of qubits in the variational circuit.")
    parser.add_argument("--learning-rate", type=float, default=0.035)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--function",
        choices=["hard", "sine"],
        default="hard",
        dest="target_function",
        help="Function to learn: 'hard' is sin(x) + 0.3 cos(3x); 'sine' is sin(x).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="PyTorch device for classical tensor work.",
    )
    parser.add_argument(
        "--target",
        default="auto",
        help="CUDA-Q target, for example auto, qpp-cpu, nvidia, nvidia-fp64.",
    )
    parser.add_argument("--seed-torch", type=int, default=7)
    parser.add_argument("--seed-cudaq", type=int, default=11)
    parser.add_argument(
        "--gradient-rule",
        choices=["parameter-shift", "finite-difference"],
        default="parameter-shift",
        help="Gradient estimator used by the PyTorch/CUDA-Q bridge.",
    )
    parser.add_argument("--shift", type=float, default=math.pi / 2)
    parser.add_argument("--finite-diff-epsilon", type=float, default=1.0e-3)
    parser.add_argument(
        "--shots",
        type=int,
        default=1024,
        help="Measurement shots per cudaq.observe() call (default 1024). "
             "Higher values reduce shot noise but increase runtime. "
             "Suggest ≤ 2000 for real QPU targets.",
    )
    parser.add_argument("--benchmark", action="store_true", help="Print wall-clock timing information.")
    parser.add_argument("--plot", action="store_true", help="Save prediction and training-loss plots.")
    parser.add_argument("--output-dir", default="./outputs_hybrid_shots")
    args = parser.parse_args()
    return Config(**vars(args))


def configure_runtime(config: Config) -> torch.device:
    """Configure PyTorch and CUDA-Q according to CLI flags."""
    torch.manual_seed(config.seed_torch)
    np.random.seed(config.seed_torch)
    cudaq.set_random_seed(config.seed_cudaq)

    if config.device == "auto":
        torch_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif config.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but torch.cuda.is_available() is False.")
        torch_device = torch.device("cuda:0")
    else:
        torch_device = torch.device("cpu")

    if config.target == "auto":
        if cudaq.num_available_gpus() > 0 and cudaq.has_target("nvidia"):
            cudaq.set_target("nvidia")
            cudaq_target = "nvidia"
        else:
            cudaq.set_target("qpp-cpu")
            cudaq_target = "qpp-cpu"
    else:
        cudaq.set_target(config.target)
        cudaq_target = config.target

    print(f"PyTorch device: {torch_device}")
    print(f"CUDA-Q target:  {cudaq_target}")
    return torch_device


def make_dataset(config: Config, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a small synthetic regression dataset."""
    x = torch.linspace(-math.pi, math.pi, config.points, device=device).reshape(-1, 1)
    if config.target_function == "hard":
        y = torch.sin(x) + 0.3 * torch.cos(3.0 * x)
    else:
        y = torch.sin(x)
    return x, y


class QuantumExpectation(Function):
    """
    PyTorch autograd bridge to a CUDA-Q expectation-value calculation.

    Input shape:  [batch_size, total_quantum_parameters]
    Output shape: [batch_size, 1]

    The backward pass intentionally calls the quantum simulator again at shifted
    parameter values. This keeps the CPU/GPU <-> simulated-QPU coupling explicit.
    """

    @staticmethod
    def forward(ctx, theta: torch.Tensor, quantum_circuit: "QuantumCircuitRunner") -> torch.Tensor:
        expectation = quantum_circuit.run(theta).reshape(-1, 1)
        ctx.quantum_circuit = quantum_circuit
        ctx.save_for_backward(theta)
        return expectation

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (theta,) = ctx.saved_tensors
        quantum_circuit = ctx.quantum_circuit
        grad_theta = torch.zeros_like(theta)

        for parameter_index in range(theta.shape[1]):
            theta_plus = theta.clone()
            theta_minus = theta.clone()
            theta_plus[:, parameter_index] += quantum_circuit.shift
            theta_minus[:, parameter_index] -= quantum_circuit.shift

            expectation_plus = quantum_circuit.run(theta_plus)
            expectation_minus = quantum_circuit.run(theta_minus)

            if quantum_circuit.gradient_rule == "parameter-shift":
                # Exact for standard one-parameter Pauli rotations.
                derivative = 0.5 * (expectation_plus - expectation_minus)
            else:
                derivative = (expectation_plus - expectation_minus) / (2.0 * quantum_circuit.shift)

            grad_theta[:, parameter_index] = grad_output.reshape(-1) * derivative

        return grad_theta, None


class QuantumCircuitRunner:
    """Owns the CUDA-Q kernel and evaluates shot-based expectation values for batched parameters."""

    def __init__(
        self,
        qubits: int,
        device: torch.device,
        gradient_rule: GradientRule,
        shift: float,
        finite_diff_epsilon: float,
        shots: int,
    ):
        if qubits < 2:
            raise ValueError("Use at least two qubits so the demo includes entanglement.")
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

            # Data re-uploading / feature angles from the classical PyTorch encoder.
            for i in range(qubits):
                ry(theta[i], q[i])

            # Entangling block.
            for i in range(qubits - 1):
                x.ctrl(q[i], q[i + 1])
            x.ctrl(q[qubits - 1], q[0])

            # Trainable variational angles. These are PyTorch nn.Parameters that
            # are concatenated with the encoder output before entering this kernel.
            offset = qubits
            for i in range(qubits):
                rz(theta[offset + i], q[i])
            offset = offset + qubits
            for i in range(qubits):
                rx(theta[offset + i], q[i])

            # A second light entangling block makes the target function less trivial.
            for i in range(qubits - 1):
                x.ctrl(q[i], q[i + 1])

        self.kernel = kernel

    @property
    def parameter_count(self) -> int:
        return 3 * self.qubits

    @property
    def classical_feature_count(self) -> int:
        return self.qubits

    @property
    def trainable_quantum_count(self) -> int:
        return 2 * self.qubits

    def run(self, theta: torch.Tensor) -> torch.Tensor:
        """Run shot-based CUDA-Q observe and return normalised expectation values on theta.device.

        The full parameter batch is passed to cudaq.observe() in one call so CUDAQ can
        dispatch circuits internally rather than sequentially from Python. shots_count
        applies to every circuit in the batch.
        """
        theta_np = theta.detach().to("cpu", dtype=torch.float64).numpy()
        results = cudaq.observe(self.kernel, self.hamiltonian, theta_np, shots_count=self.shots)

        # CUDAQ returns a list when broadcasting over a parameter batch, a single
        # observe_result otherwise.
        if isinstance(results, list):
            values = [result.expectation() / self.qubits for result in results]
        else:
            values = [results.expectation() / self.qubits]

        return torch.tensor(values, dtype=theta.dtype, device=self.device)


class QuantumLayer(nn.Module):
    """A CUDA-Q expectation-value layer with trainable quantum parameters."""

    def __init__(self, runner: QuantumCircuitRunner):
        super().__init__()
        self.runner = runner
        self.quantum_weights = nn.Parameter(
            0.10 * torch.randn(runner.trainable_quantum_count, dtype=torch.float32)
        )

    def forward(self, encoded_features: torch.Tensor) -> torch.Tensor:
        batch_size = encoded_features.shape[0]
        weights = self.quantum_weights.to(encoded_features.device).expand(batch_size, -1)
        theta = torch.cat([encoded_features, weights], dim=1)
        return QuantumExpectation.apply(theta, self.runner)


class HybridSineQNN(nn.Module):
    """Small classical/quantum/classical PyTorch model."""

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
        encoded = self.encoder(x)
        q_expectation = self.quantum(encoded)
        return self.head(q_expectation)


def train(config: Config) -> tuple[HybridSineQNN, list[float], torch.Tensor, torch.Tensor, torch.Tensor]:
    device = configure_runtime(config)
    x, y = make_dataset(config, device)

    runner = QuantumCircuitRunner(
        qubits=config.qubits,
        device=device,
        gradient_rule=config.gradient_rule,
        shift=config.shift,
        finite_diff_epsilon=config.finite_diff_epsilon,
        shots=config.shots,
    )
    model = HybridSineQNN(runner, hidden=config.hidden).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_fn = nn.MSELoss()
    losses: list[float] = []

    print(f"Training points: {config.points}")
    print(f"Target function:  {'sin(x) + 0.3 cos(3x)' if config.target_function == 'hard' else 'sin(x)'}")
    print(f"Qubits:           {config.qubits}")
    print(f"Quantum params:   {runner.parameter_count} = {runner.classical_feature_count} encoded + {runner.trainable_quantum_count} trainable")
    print(f"Gradient rule:    {config.gradient_rule}")
    print(f"Shots/call:       {config.shots:,}  (shot noise σ ≈ {1.0 / math.sqrt(config.shots):.4f} per term)")

    start = time.perf_counter()
    for epoch in range(config.epochs):
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        loss = loss_fn(prediction, y)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        losses.append(float(loss.detach().cpu()))

        should_print = epoch == 0 or (epoch + 1) % max(1, config.epochs // 10) == 0
        if should_print:
            elapsed = time.perf_counter() - epoch_start
            timing = f", epoch time={elapsed:.3f}s" if config.benchmark else ""
            print(f"Epoch {epoch + 1:4d}/{config.epochs} | MSE={losses[-1]:.8f}{timing}")

    total = time.perf_counter() - start
    if config.benchmark:
        print(f"Total training time: {total:.3f}s")
        print(f"Average epoch time:  {total / max(1, config.epochs):.3f}s")

    model.eval()
    with torch.no_grad():
        final_prediction = model(x)
        final_loss = loss_fn(final_prediction, y).item()
    print(f"Final MSE: {final_loss:.8f}")
    return model, losses, x, y, final_prediction


def save_plots(
    config: Config,
    losses: list[float],
    x: torch.Tensor,
    y: torch.Tensor,
    prediction: torch.Tensor,
) -> None:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x_cpu = x.detach().cpu().numpy().reshape(-1)
    y_cpu = y.detach().cpu().numpy().reshape(-1)
    pred_cpu = prediction.detach().cpu().numpy().reshape(-1)

    plt.figure(figsize=(8, 5))
    plt.plot(x_cpu, y_cpu, label="target")
    plt.plot(x_cpu, pred_cpu, label="hybrid prediction")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Hybrid PyTorch + CUDA-Q function fit  ({config.shots:,} shots)")
    plt.legend()
    plt.tight_layout()
    prediction_path = output_dir / "hybrid_sine_prediction.png"
    plt.savefig(prediction_path, dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(losses)
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.title(f"Training loss  ({config.shots:,} shots/call)")
    plt.tight_layout()
    loss_path = output_dir / "hybrid_sine_loss.png"
    plt.savefig(loss_path, dpi=160)
    plt.close()

    print(f"Saved prediction plot: {prediction_path.resolve()}")
    print(f"Saved loss plot:       {loss_path.resolve()}")


def main() -> None:
    config = parse_args()
    _, losses, x, y, prediction = train(config)
    if config.plot:
        save_plots(config, losses, x, y, prediction)


if __name__ == "__main__":
    main()
