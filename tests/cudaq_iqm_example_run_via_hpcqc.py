import cudaq
import os

from pathlib import Path

# Set up the iqm server URL and token file path
# target_url = "https://<qpu-node>.<private-cluster>.lrz.de/"
target_url = "https://localhost/"
token_file = ".iqmclient_token"
target = "iqm"
with open(token_file) as f:
    token = f.read()
    print(f"Using token from {token_file}")
    print(f"Token: {token[:4]}...{token[-4:]}")

# Set the IQM token as an environment variable
os.environ["IQM_TOKEN"] = token
cudaq.set_target(target, url=target_url)

# Define a simple kernel that applies a Hadamard gate to 
# a qubit and measures it
@cudaq.kernel
def ghz(numQubits:int):
    qubits = cudaq.qvector(numQubits)
    h(qubits.front())
    for i, qubit in enumerate(qubits.front(numQubits - 1)):
        x.ctrl(qubit, qubits[i + 1])

counts = cudaq.sample(ghz, 10)
for bits, count in counts:
    print('Observed {} {} times.'.format(bits, count))
