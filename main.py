# -*- coding: utf-8 -*-
"""
Created on Sat Nov 14 14:41:58 2026

@author: joeco
"""

# quantum phase estimator simulator that compares QPE to IQPE in resource cost and correctness.
# uses qiskit.

import numpy as np
import scipy
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate, QFTGate, StatePreparation
import qiskit_aer as aer
from collections import defaultdict, Counter
import pandas as pd


# hamiltonian (the pi bond for ethylene, estimated)
H = np.matrix([[1, -0.25, -0.25, 0],
               [-0.25, 0, 0, -0.25],
               [-0.25, 0, 0, -0.25],
               [0, -0.25, -0.25, 1]])

# basis states for this system
A = np.array([1, 0, 0, 0]) 
B = np.array([0, 1, 0, 0])
C = np.array([0, 0, 1, 0])
D = np.array([0, 0, 0, 1])

# hartree-fock determinant to use as psi
psi = 1/2 * (A+B+C+D)

# make U from H to use in circuit
t_0 = 1
U = scipy.linalg.expm(-1j*H*t_0)


# make QPE circuit
def make_qpe_circuit(precision, U, psi):
    sys = [0, 1]
    phase = [sys[-1]+i for i in range(1, precision+1)]
    
    qc = QuantumCircuit(precision+len(sys), precision)
    qc.append(StatePreparation(psi), sys)
    
    # phase qubits are the ones that get measured so these need H gates
    for i in phase:
        qc.h(i)
        
    # then we need to apply some controlled-Unitary gates
    for j in range(precision):
        # the UnitaryGate(Ujk).control() form controlled the wrong qubit; the
        # explicit 8x8 block with control = the qubit listed LAST works.
        I4  = np.eye(4)
        Ujk = np.linalg.matrix_power(U, 2**j)          # 4x4
        C_j = np.block([[I4,  np.zeros((4,4))],
                        [np.zeros((4,4)), Ujk]])        # 8x8
        qc.append(UnitaryGate(C_j, num_qubits=3), [sys[0], sys[1], phase[j]])
        
    # then apply inverse QFT
    qc.append(QFTGate(precision).inverse(), phase)
    
    # measure all data qubits
    for i, p in enumerate(phase):
        qc.measure(p, i)
        
    return qc

# from counts get phases
def counts_to_phis(counts, m):
    acc = defaultdict(int)
    for bitstr, n in counts.items():
        x   = int(bitstr, 2)          # c0 is LSB -> correct value
        phi = x / 2**m
        acc[phi] += n
    return dict(acc)

def phi_to_E(phi, t0):
    # U = e^{-iHt0} -> e^{2pi i phi} = e^{-i E t0} -> E = -2pi phi/t0 (mod 2pi/t0).
    # Raw value -2pi*phi/t0 lives in [-2pi/t0, 0). Wrapping with %(2pi/t0)
    # folds a NEGATIVE energy up to (2pi/t0 - |E|)  (e.g. -0.196 -> +6.087).
    # Instead wrap into the principal (symmetric) branch (-pi/t0, pi/t0].
    E = -2.0*np.pi*phi/t0
    half = np.pi/t0
    return (E + half) % (2.0*half) - half


def run_qpe(precision=6, shots=10000, psi=psi):
    """Run the Shor QPE and return (buckets, precision, shots).

    buckets maps each measured integer x in [0, 2**precision) to its shot
    count -- i.e. the full measured spectrum, not just the top peak.
    """
    sim = aer.StatevectorSimulator()
    qc = transpile(make_qpe_circuit(precision, U, psi), sim)
    counts = sim.run(qc, shots=shots).result().get_counts()
    N = 2 ** precision
    buckets = Counter()
    for bitstr, n in counts.items():
        buckets[int(bitstr, 2) % N] += n
    return buckets, precision, shots


if __name__ == "__main__":
    buckets, precision, shots = run_qpe()
    N = 2 ** precision
    top = sorted(buckets.items(), key=lambda kv: -kv[1])[:5]
    print(f"Shor QPE: precision={precision} ({N} buckets), shots={shots}")
    print(f"{'x':>5} {'phi':>8} {'E (Ha)':>9} {'shots':>7}")
    for x, n in top:
        phi = x / N
        print(f"{x:5d} {phi:8.4f} {phi_to_E(phi, t_0):+9.4f} {n:7d}")
