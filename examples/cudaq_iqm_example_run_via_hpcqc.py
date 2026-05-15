import cudaq
import os

from pathlib import Path

# Set up the target and token for authentication
target_url = "<iqm-target-url>"
target = "iqm"
os.environ["IQM_TOKEN"] = ""
cudaq.set_target(target, url=target_url)

# Define a simple kernel that applies a Hadamard gate to 
# a qubit and measures it
@cudaq.kernel
def ghz(numQubits:int):
    qubits = cudaq.qvector(numQubits)
    h(qubits.front())
    for i, qubit in enumerate(qubits.front(numQubits - 1)):
        x.ctrl(qubit, qubits[i + 1])

counts = cudaq.sample(ghz, 100)
for bits, count in counts:
    print('Observed {} {} times.'.format(bits, count))
