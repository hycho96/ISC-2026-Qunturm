import os

from qiskit import QuantumCircuit
from qiskit import transpile
from iqm.qiskit_iqm import IQMProvider

# Set up the IQM provider and backend
iqm_server_url = 'https://<qpu-node>.<private-cluster>.lrz.de/'
token_file = "../.iqmclient_eqe1_token"
with open(token_file) as f:
    token = f.read().strip()
    print(f"Using token from {token_file}")
    print(f"Token: {token[:4]}...{token[-4:]}")
os.environ["IQM_TOKEN"] = token

provider = IQMProvider(iqm_server_url)
backend = provider.get_backend()

# Create a simple quantum circuit
circuit = QuantumCircuit(3)
circuit.h(0)
circuit.cx(0, 1)
circuit.cx(0, 2)
circuit.measure_all()

print(circuit.draw(output='text'))

# Transpile the circuit for the IQM backend and run it
transpiled_circuit = transpile(circuit, backend=backend)
job = backend.run(transpiled_circuit, shots=1000)

# Get the results and print the counts
print("Job submitted, waiting for results...")
result = job.result()
print("Results:")
print(result.get_counts())
