# Quantum Phase Estimation — Shor QPE vs. IPEA

Phase estimation of a molecular Hamiltonian, comparing **Shor QPE** (all
phase/ancilla qubits in parallel) with **iterative phase estimation (IPEA)**
(a single reused ancilla qubit). A study of fault-tolerant quantum-computing
methods for quantum-chemistry workloads.

## The problem

A 4-level "ethylene π-bond" Hamiltonian (in a chosen basis):

```
   (A   B   C   D)
H = | 1.00 -0.25 -0.25  0.00 |
    | -0.25  0.00  0.00 -0.25 |
    | -0.25  0.00  0.00 -0.25 |
    | 0.00 -0.25 -0.25  1.00 |
```

with unitary `U = exp(-i H t_0)`, `t_0 = 1`, and the Hartree–Fock determinant
`ψ = ½(|A⟩ + |B⟩ + |C⟩ + |D⟩)` as the input state.

Exact spectrum (`numpy.linalg.eigvalsh`): **E = {−0.2071, 0, +1.0, +1.2071} Ha.**

## Files

| File | Purpose |
|------|---------|
| `main.py` | Shor QPE in Qiskit: controlled-U^k circuit, inverse QFT, `counts → φ → E`, `run_qpe()` |
| `iqpe.py` | Iterative phase estimation (IPEA), Dobšiček et al. [quant-ph/0610214](https://arxiv.org/abs/quant-ph/0610214) Fig. 2 — single-ancilla adaptive loop |
| `report.py` | Runs both on the same `H` / `ψ`, writes `report.md` + `spectrum.png` |
| `report.md` | Generated report: true + measured spectra, side-by-side eigenvalues, resource table |
| `spectrum.png` | Generated figure: measured spectra vs. exact eigenvalues |

## How to run

Requires: `numpy`, `scipy`, `qiskit`, `qiskit-aer`, `matplotlib`.

```bash
python main.py      # Shor QPE demo
python iqpe.py      # IPEA demo
python report.py    # generate report.md + spectrum.png
```

## Results

Both methods recover the two dominant eigenvalues — the HF superposition has
weight only on `E = −0.2071` (≈85%) and `E = +1.2071` (≈15%); by symmetry its
overlap with the two middle eigenstates is exactly zero. IPEA's finer grid
(`N = 1024`) lands closer to the exact values than Shor (`N = 64`):

| true E (Ha) | Shor QPE | IPEA |
|-------------|----------|------|
| −0.2071 | −0.1963 | −0.2086 |
| +1.2071 | +1.1781 | +1.2088 |

![Phase-estimation spectra](spectrum.png)

See [report.md](report.md) for the full spectra and the resource comparison.

## QPE vs. IPEA — the trade-off

| | **Shor QPE** | **IPEA** |
|---|--------------|----------|
| ancilla qubits | `m` in parallel | `1` reused per bit |
| largest `U` power | `U^{2^{m-1}}` | `U^{2^{m-1}}` |
| total `U` applications | `2^m − 1` | same total, one at a time |
| measurement | `m` qubits, one readout | 1 qubit, `m` sequential readouts |
| post-processing | inverse QFT on `m` qubits | per-bit feedback angle |
| fault-tolerance | `m` logical qubits in parallel | 1 logical qubit + feedback loop |

IPEA trades wall-clock time (sequential, adaptive) for a **single ancilla
qubit** — the key advantage for fault-tolerant / near-term hardware.
