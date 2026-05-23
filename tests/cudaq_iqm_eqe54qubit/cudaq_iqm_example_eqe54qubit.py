import os
import cudaq
from pathlib import Path

# Set up token file path
token_file = "../.iqmclient_eqe1_token"
target = "iqm"
with open(token_file) as f:
    token = f.read().strip()
    print(f"Using token from {token_file}")
    print(f"Token: {token[:4]}...{token[-4:]}")

# Set the IQM token as an environment variable
os.environ["IQM_TOKEN"] = token

# Set target url
target_url = "https://<qpu-node>.<private-cluster>.lrz.de/station"
cudaq.set_target(target, url=target_url)

# Define a simple kernel that applies a Hadamard gate to 
# a qubit and measures it
@cudaq.kernel
def ghz(numQubits:int):
    qubits = cudaq.qvector(numQubits)
    h(qubits.front())
    for i, qubit in enumerate(qubits.front(numQubits - 1)):
        x.ctrl(qubit, qubits[i + 1])

counts = cudaq.sample(ghz, 4, shots_count=1000)
for bits, count in counts.items():
    print('Observed {} {} times.'.format(bits, count))
