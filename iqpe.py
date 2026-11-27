# -*- coding: utf-8 -*-
"""
Created on Sat Nov 14 22:09:40 2026

@author: joeco
"""

'''
Iterative Phase Estimation (IPEA) exactly as in
Dobšiček, Johansson, Shumeiko, Wendin, quant-ph/0610214, Fig. 2.

  |0> --- H --*-- Rz(omega_k) -- H -- x_k
  |psi> ----- U^{2^{k-1}} (controlled, ancilla = control) ----- |psi>

* one ancilla (phase) qubit per bit,
* bits extracted LSB->MSB  (k runs m -> 1),
* feedback  omega_k = -2*pi*(0.0 x_{k+1}...x_m),   omega_m = 0,
* each bit is DETERMINISTIC if the system is in an eigenstate;
  for a superposition (your HF determinant) it becomes a distribution --
  the dominant bucket is the eigenvalue you want.

Runs in the SAME style as main.py (same H, psi, U), but uses a numpy
statevector because the feedback omega_k depends on the previous
measurement outcomes within a run (adaptive). Each gate below has a direct
Qiskit equivalent: H_anc = H on the ancilla, controlled_U(p) = your
existing 8x8 controlled-U^p block, Rz(omega) = qiskit Rz(omega) on the ancilla.
'''

import numpy as np
import scipy
from collections import Counter

# Problem (identical to main.py)
H = np.asarray(np.matrix([[1, -0.25, -0.25, 0],
                          [-0.25, 0, 0, -0.25],
                          [-0.25, 0, 0, -0.25],
                          [0, -0.25, -0.25, 1]]), dtype=complex)

t_0 = 1.0

U = scipy.linalg.expm(-1j * H * t_0)              # 4x4 unitary
A = np.array([1, 0, 0, 0], dtype=complex)
B = np.array([0, 1, 0, 0], dtype=complex)
C = np.array([0, 0, 1, 0], dtype=complex)
D = np.array([0, 0, 0, 1], dtype=complex)


w, V = np.linalg.eigh(H) # ground-truth spectrum
ground = V[:, 0] / np.linalg.norm(V[:, 0])   # E = -0.2071, the |c|^2 = 0.854 state
# psi = ground 
                          

# ---------------------------------------------------------------------------
# IPEA operators.  State space = ancilla(2) x system(4) = 8-dim;
# the ancilla is the TOP 2-dim block (== the qubit listed LAST in Qiskit).
# ---------------------------------------------------------------------------
H2 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

H_anc = np.kron(H2, np.eye(4))                     # Hadamard on the ancilla


def controlled_U(p):
    """|0><0|_a I_s + |1><1|_a U^p   (8x8). Same block you used in main.py."""
    Up = np.linalg.matrix_power(U, p)
    return np.block([[np.eye(4), np.zeros((4, 4))],
                     [np.zeros((4, 4)), Up]])


def Rz(omega):
    """
    Z-rotation on the ancilla: relative phase e^{i omega} on |1>
    (== qiskit Rz(omega), global phase dropped).
    """
    return np.kron(np.diag([1.0, np.exp(1j * omega)]), np.eye(4))


def measure_ancilla(state):
    """Sample the ancilla (top block) and collapse. Returns (bit, new_state)."""
    p0 = np.vdot(state[:4], state[:4]).real
    p1 = np.vdot(state[4:], state[4:]).real
    bit = 0 if np.random.rand() < p0 else 1
    s = state.copy()
    if bit == 0:
        s[4:] = 0.0
    else:
        s[:4] = 0.0
    return bit, s / np.linalg.norm(s)


def feedback_angle(bits, k, m):
    """omega_k = -2*pi * (0.0 x_{k+1} ... x_m).  Empty sum -> 0 (== omega_m)."""
    s = 0.0
    for j in range(k + 1, m + 1):
        s += bits[j] * 2 ** (-(j - k + 1))
    return -2.0 * np.pi * s


def iqpe_one_run(psi_curr, m):
    """One adaptive run of Fig.-2 IPEA. Returns phi = 0.x_1...x_m in [0,1)."""
    state = np.zeros(8, dtype=complex)
    state[:4] = psi_curr                           # |0>_anc |psi_curr>_sys
    bits = {}
    for k in range(m, 0, -1):                       # LSB (k=m) -> MSB (k=1)
        state = H_anc @ state
        state = controlled_U(2 ** (k - 1)) @ state
        state = Rz(feedback_angle(bits, k, m)) @ state
        state = H_anc @ state
        bits[k], state = measure_ancilla(state)
        # --- RESET the ancilla to |0> for the next bit (standard IPEA) -----
        sys_part = state[:4] if bits[k] == 0 else state[4:]
        state = np.zeros(8, dtype=complex)
        state[:4] = sys_part
        
    return sum(bits[k] * 2 ** (-k) for k in range(1, m + 1))


def iqpe_distribution(psi_curr, m, nruns=20000, seed=1):
    np.random.seed(seed)
    return [iqpe_one_run(psi_curr, m) for _ in range(nruns)]


def phi_to_E(phi, t0=1.0):
    # E = -2pi phi/t0 is defined mod 2pi/t0; raw value sits in [-2pi/t0, 0).
    # %(2pi/t0) folds negative energies up (e.g. -0.196 -> +6.087). Use the
    # principal (symmetric) branch (-pi/t0, pi/t0] so every eigenvalue in this
    # spectrum (-0.207, 0, +1, +1.207) comes out with the correct sign.
    E = -2.0 * np.pi * phi / t0
    half = np.pi / t0
    return (E + half) % (2.0 * half) - half


def project_out(psi, v):
    v = v / np.linalg.norm(v)
    p = psi - np.vdot(v, psi) * v
    n = np.linalg.norm(p)
    return None if n < 1e-12 else p / n


# Driver: find dominant eigenvalue, project it out, repeat
def main():
    m = 10
    nruns = 10000
    N = 2 ** m
    
    psis = []
    psis.append(0.5 * (A + B + C + D))                        # HF determinant (superposition)
    psis.append((C - B) / np.linalg.norm(C-B)) # eigenvector [0, -1, 1, 0] for E=0
    psis.append((D - A) / np.linalg.norm(D-A)) # eigenvector [-1, 0, 0, 1] for E = 1
    psis.append(np.array([1, -0.4142, -0.4142, 1]) / np.linalg.norm([1, -0.4142, -0.4142, 1])) # eigenstate for E = 1.2071
    psis.append(np.array([1, 2.4142, 2.4142, 1]) / np.linalg.norm([1, 2.4142, 2.4142, 1])) # ground state E = -0.2071 (manual)

    for psi in psis:
        print(f"IPEA (quant-ph/0610214 Fig.2) on the psi {psi}")
        print("overlap of psi with each eigenstate:")
        for i in range(4):
            print(f"   E={w[i]:+.4f} Ha   |c|^2={abs(np.vdot(V[:, i], psi)) ** 2:.4f}")
    
        active = [i for i in range(4) if abs(np.vdot(V[:, i], psi)) ** 2 > 1e-6]
        active.sort(key=lambda i: -abs(np.vdot(V[:, i], psi)) ** 2)
        
        pool = psi.copy()
        for eidx in active:
            phis = iqpe_distribution(pool, m, nruns)
            buckets = Counter(int(round(p * N)) % N for p in phis)
            top = sorted(buckets.items(), key=lambda kv: -kv[1])[:3]
            print(f"\n--- true E = {w[eidx]:+.4f} Ha  (top {len(top)} buckets of {nruns}) ---")
            print(f"   x/{N}    phi      E (Ha)      count   frac")
            
            for x, n in top:
                phi = x / N
                print(f"   {x:3d}    {phi:.4f}   {phi_to_E(phi):+7.4f}   {n:6d}   {n/nruns:.3f}")
                
            print()

            pool = project_out(pool, V[:, eidx])
            
    print("\n(note: for a superposition the bits are not deterministic; the")
    print("dominant bucket is the eigenvalue. Projecting out each found state")
    print("before the re-run is what isolates the next one.)\n")
    

if __name__ == "__main__":
    main()
    
    
    
    
    
    