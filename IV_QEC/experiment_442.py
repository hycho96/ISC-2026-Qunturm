import argparse
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Run the CUDA-Q QEC memory experiment.", allow_abbrev=False)
    parser.add_argument("--cpu-only", action="store_true", help="Run only the qpp-cpu simulation section")
    parser.add_argument("--shots", type=int, default=1000, help="Shots per logical state")
    parser.add_argument(
        "--target-url",
        default=os.environ.get("IQM_TARGET_URL", "<iqm-target-url>"),
        help="IQM target URL for the QPU section",
    )
    return parser.parse_args()


ARGS = parse_args()
# CUDA-Q parses sys.argv at import time. Strip tutorial script flags first.
sys.argv = [sys.argv[0]]

import cudaq

@cudaq.kernel
def prepare_state(logical_state:list[bool]) -> cudaq.qview:
    '''
    Input: logical_state. List of two booleans.
    Output: data_qubits. 4-qubit qvector of physical qubits, prepared in the logical state |logical_state>
    '''

    data_qubits = cudaq.qvector(4)

    # Prepare the state |00>_L
    h(data_qubits[0])
    for i in range(1,4):
        x.ctrl(data_qubits[0],data_qubits[i])
    
    if logical_state[0]:
        x(data_qubits[0])
        x(data_qubits[2])
    if logical_state[1]:
        x(data_qubits[2])
        x(data_qubits[3])

    return data_qubits

@cudaq.kernel
def measure_stabilizers(data_qubits: cudaq.qview, ancilla_qubits: cudaq.qview):
    for qubit in data_qubits:
        # ZZZZ stabilizer:
        # For every data qubit, flip the first ancilla if the data qubit is a 1. TASK: Convince yourself that this flips the ancilla if and only if an even number of data qubits are 1.
        x.ctrl(qubit, ancilla_qubits[0])

        # XXXX stabilizer:
        # For every data qubit, flip the second ancilla if the data qubit is a -. TASK: Convince yourself that this circuit works correctly!
        h(qubit)
        x.ctrl(qubit, ancilla_qubits[1])
        h(qubit)

    # Now measure the ancilla, but not the data qubits
    mz(ancilla_qubits)


@cudaq.kernel
def simplified_memory_expt(target_logical:list[bool]):
    data = prepare_state(target_logical)
    ancilla = cudaq.qvector(2)
    measure_stabilizers(data, ancilla)
    mz(data)

def process_experiment(target_logical:list[bool], measurements:dict):
    undetected_errors = 0
    match target_logical:
        case [False, False]:
            good_results = ['0000','1111']
        case [False, True]:
            good_results = ['0011','1100']
        case [True, False]:
            good_results = ['0101','1010']
        case [True, True]:
            good_results = ['0110','1001']
    
    rev = cudaq.get_target().name=="iqm"

    for bitstring in measurements.keys():
        if rev:
            bitstring = bitstring[::-1] #reverse bitstrings if running on hardware. TODO: check this once ordering issue has been fixed.
        if bitstring[0:2] == '00' and bitstring[2:] not in good_results:
            undetected_errors += measurements[bitstring]
    
    return undetected_errors/sum(measurements.values())

shots = ARGS.shots
logical_list = [[a, b] for a in [False, True] for b in [False,True]]

cudaq.set_target("qpp-cpu") # Run on CPU if you don't have access to GPUs
#cudaq.set_target("nvidia") # Run on GPU

print(f"Simulation: Current target is {cudaq.get_target().name}",)

for logical in logical_list:
    results = cudaq.sample(simplified_memory_expt,logical,shots_count=shots)
    counts = dict(results.items())
    undetected_rate = process_experiment(logical,counts)
    print("Undetected logical errors for state ",  logical, ": ",undetected_rate)

if ARGS.cpu_only:
    print("CPU-only mode requested; skipping QPU section.")
    raise SystemExit(0)

token = os.environ.get("IQM_TOKEN", "").strip()
if not token:
    token = input("Input your API token, or press Enter to skip QPU run: ").strip()

if not token:
    print("No IQM token provided; skipping QPU section.")
    raise SystemExit(0)

os.environ["IQM_TOKEN"] = token

iqm_url = ARGS.target_url # Run on IQM Resonance cloud machines if you don't currently have access to LRZ EQE
#iqm_url = "https://<qpu-node>.<private-cluster>.lrz.de/station"

cudaq.set_target("iqm", url=iqm_url)

print(f"QPU: Current target is {cudaq.get_target().name}",)

for logical in logical_list:
    results = cudaq.sample(simplified_memory_expt,logical,shots_count=shots)
    print(results)
    counts = dict(results.items())
    undetected_rate = process_experiment(logical,counts)
    print("Undetected logical errors for state ",  logical, ": ",undetected_rate)
