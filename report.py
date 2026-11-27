# -*- coding: utf-8 -*-
"""
report.py — run the Shor QPE (main.py) and the IPEA (iqpe.py) on the SAME
Hamiltonian and input state, capture the full measured SPECTRA (not just the
dominant eigenvalues), and write a GitHub-ready report:

    spectrum.png   matplotlib figure: true spectrum + both measured spectra
    report.md      Markdown report: Hamiltonian, true spectrum, both spectra,
                   recovered eigenvalues (side by side), resource comparison

Both algorithms share the same Hamiltonian and the same Hartree-Fock
determinant input, so the comparison is apples-to-apples.

Run inside the Quantum_network_optimization conda environment:

    python report.py

Outputs are written next to this file so they can be committed to GitHub.
"""
import os
from collections import Counter

import numpy as np

import matplotlib
matplotlib.use("Agg")          # headless backend: render to file, no display
import matplotlib.pyplot as plt

# --- reuse the project's own implementations (single source of truth) -------
from main import H, U, psi, t_0, phi_to_E, run_qpe
from iqpe import iqpe_distribution

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PNG = os.path.join(OUT_DIR, "spectrum.png")
MD = os.path.join(OUT_DIR, "report.md")

# --- configuration ----------------------------------------------------------
QPE_PRECISION = 6            # main.py's default (64 buckets)
QPE_SHOTS     = 20000
IPEA_M        = 10           # iqpe.py's default (1024 buckets)
IPEA_RUNS     = 20000

# --- true spectrum ----------------------------------------------------------
w_true = np.linalg.eigvalsh(np.asarray(H, dtype=complex))   # ascending


def buckets_to_spectrum(buckets, N):
    """Return (sorted-by-E list of (E, frac), total_shots) for a bucket dict."""
    total = sum(buckets.values()) or 1
    data = sorted(((phi_to_E(x / N, t_0), c / total) for x, c in buckets.items()
                   if c > 0), key=lambda t: t[0])
    return data, total


def top_buckets(buckets, N, k=5):
    top = sorted(buckets.items(), key=lambda kv: -kv[1])[:k]
    return [(x, c, x / N, phi_to_E(x / N, t_0)) for x, c in top]


def nearest_peak_E(buckets, N, target):
    """Energy of the measured bucket closest to `target` (for side-by-side)."""
    best = None
    for x, c in buckets.items():
        if c == 0:
            continue
        E = phi_to_E(x / N, t_0)
        if best is None or abs(E - target) < abs(best - target):
            best = E
    return best


# --- run both algorithms ----------------------------------------------------
def build_report():
    # Shor QPE
    shor_buckets, qpe_m, qpe_shots = run_qpe(QPE_PRECISION, QPE_SHOTS, psi)
    shor_N = 2 ** qpe_m

    # IPEA (iterative)
    phis = iqpe_distribution(psi, IPEA_M, IPEA_RUNS, seed=1)
    ipea_N = 2 ** IPEA_M
    ipea_buckets = Counter(int(round(p * ipea_N)) % ipea_N for p in phis)

    shor_spec, shor_total = buckets_to_spectrum(shor_buckets, shor_N)
    ipea_spec, ipea_total = buckets_to_spectrum(ipea_buckets, ipea_N)

    # --- figure -------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for ax, (spec, N, total), title in [
        (axes[0], (shor_spec, shor_N, shor_total),
         f"Shor QPE  (m={qpe_m}, N={shor_N}, {shor_total} shots)"),
        (axes[1], (ipea_spec, ipea_N, ipea_total),
         f"IPEA / iterative QPE  (m={IPEA_M}, N={ipea_N}, {ipea_total} runs)"),
    ]:
        E = [e for e, _ in spec]
        F = [f for _, f in spec]
        ax.bar(E, F, width=2 * np.pi / N, color="#4C72B0", alpha=0.85,
               edgecolor="none")
        for e in w_true:
            ax.axvline(e, color="crimson", linestyle="--", linewidth=1.1,
                       alpha=0.75)
        ax.set_ylabel("fraction of shots")
        ax.set_title(title)
        ax.set_xlim(-np.pi, np.pi)
        ax.grid(axis="y", alpha=0.3)
    axes[1].set_xlabel("energy  E  (Ha)")
    axes[1].legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color="#4C72B0", alpha=0.85,
                      label="measured spectrum"),
        plt.Line2D([0], [0], color="crimson", linestyle="--",
                   label="true eigenvalues (eigh)"),
    ], loc="upper right", framealpha=0.9)
    fig.suptitle("Phase estimation of the ethylene \u03c0-bond Hamiltonian: "
                 "Shor QPE vs. IPEA", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(PNG, dpi=150)
    plt.close(fig)

    # --- Markdown -----------------------------------------------------------
    L = []
    L.append("# Quantum Phase Estimation — Shor QPE vs. IPEA\n")
    L.append("Comparison of **Shor QPE** (`main.py`) and **iterative phase "
             "estimation / IPEA** (`iqpe.py`, Dobšiček et al., "
             "[quant-ph/0610214](https://arxiv.org/abs/quant-ph/0610214) Fig. 2) "
             "on the same 4-level \"ethylene π-bond\" Hamiltonian, with the same "
             "Hartree–Fock determinant input state.\n")

    L.append("## Hamiltonian\n")
    L.append("```")
    L.append("   (A  B  C  D)")
    L.append("H = | 1.00 -0.25 -0.25  0.00 |   U = exp(-i H t_0),  t_0 = 1")
    L.append("    | -0.25  0.00  0.00 -0.25 |")
    L.append("    | -0.25  0.00  0.00 -0.25 |")
    L.append("    |  0.00 -0.25 -0.25  1.00 |")
    L.append("```")
    L.append("\nInput state: `ψ = ½(|A⟩ + |B⟩ + |C⟩ + |D⟩)` (HF determinant).\n")

    L.append("## True spectrum  (`numpy.linalg.eigvalsh`)\n")
    L.append("| # | E (Ha) |")
    L.append("|---|--------|")
    for i, e in enumerate(w_true):
        L.append(f"| {i} | {e:+.4f} |")
    L.append("")

    L.append("## Measured spectra\n")
    L.append("![Phase-estimation spectra](spectrum.png)\n")
    L.append("Each bar is one measured bucket (fraction of shots); the red dashed "
             "lines are the exact eigenvalues. IPEA uses finer resolution "
             f"(N={ipea_N} vs. N={shor_N} buckets), so its peaks are narrower.\n")

    def spectrum_section(name, buckets, N, total, header):
        L.append(f"### {name}\n")
        L.append(header)
        L.append("| bucket x | φ = x/N | E (Ha) | shots | frac |")
        L.append("|----------|---------|--------|-------|------|")
        for x, c, phi, E in top_buckets(buckets, N, 6):
            L.append(f"| {x} | {phi:.4f} | {E:+.4f} | {c} | {c/total:.3f} |")
        L.append("")

    spectrum_section(
        f"Shor QPE  (m={qpe_m}, N={shor_N}, {shor_total} shots)",
        shor_buckets, shor_N, shor_total,
        f"Top buckets out of {shor_total} shots:\n")
    spectrum_section(
        f"IPEA  (m={IPEA_M}, N={ipea_N}, {ipea_total} runs)",
        ipea_buckets, ipea_N, ipea_total,
        f"Top buckets out of {ipea_total} runs:\n")

    L.append("## Recovered eigenvalues (side by side)\n")
    L.append("For each exact eigenvalue, the nearest measured peak from each method:\n")
    L.append("| true E (Ha) | Shor QPE (Ha) | err (Ha) | IPEA (Ha) | err (Ha) |")
    L.append("|-------------|---------------|----------|-----------|----------|")
    for e in w_true:
        sq = nearest_peak_E(shor_buckets, shor_N, e)
        ip = nearest_peak_E(ipea_buckets, ipea_N, e)
        L.append(f"| {e:+.4f} | {sq:+.4f} | {abs(sq-e):.4f} | "
                 f"{ip:+.4f} | {abs(ip-e):.4f} |")
    L.append("")

    L.append("## Resource comparison (per m bits of precision)\n")
    L.append("| | **Shor QPE** | **IPEA / iterative** |")
    L.append("|---|--------------|----------------------|")
    L.append("| phase/ancilla qubits | `m` (all at once) | `1` (reused per bit) |")
    L.append("| largest `U` power | `U^{2^{m-1}}` | `U^{2^{m-1}}` |")
    L.append("| total `U` applications | `2^{m-1} + … + 1 = 2^m − 1` | same total, one at a time |")
    L.append("| classical post-processing | inverse QFT on `m` qubits | per-bit feedback angle |")
    L.append("| measurement | `m` qubits, one joint readout | 1 qubit, `m` sequential readouts |")
    L.append("| fault-tolerance | `m` logical qubits in parallel | 1 logical qubit + feedback loop |")
    L.append("")
    L.append("Both recover the **same spectrum**; IPEA trades wall-clock time "
             "(sequential, adaptive) for a **single ancilla qubit** — the key "
             "advantage for fault-tolerant / near-term hardware.\n")

    L.append("## Notes\n")
    L.append("- Phase is defined mod `2π/t_0`; energies are unwrapped to the "
             "principal branch `(-π/t_0, π/t_0]` so negative eigenvalues stay "
             "negative (see `phi_to_E`).")
    L.append(f"- Bucket resolution is `2π/(N·t_0)` Ha: Shor ≈ "
             f"{2*np.pi/shor_N:.3f} Ha, IPEA ≈ "
             f"{2*np.pi/ipea_N:.3f} Ha — finer resolution explains IPEA's tighter "
             "peaks.")
    L.append("- For a superposition input the bits are not deterministic; the "
             "dominant bucket is the eigenvalue (project-and-rerun isolates the rest).")
    L.append("")
    L.append("---")
    L.append("_Generated by `report.py` (runs `main.py` + `iqpe.py`)._"
             "\n")

    with open(MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))

    # --- console summary ----------------------------------------------------
    print("report.py: wrote")
    print("  ", MD)
    print("  ", PNG)
    print(f"Shor QPE top:  {[(round(phi_to_E(x/shor_N, t_0),4), c) for x,c in sorted(shor_buckets.items(), key=lambda kv:-kv[1])[:2]]}")
    print(f"IPEA   top:  {[(round(phi_to_E(x/ipea_N, t_0),4), c) for x,c in sorted(ipea_buckets.items(), key=lambda kv:-kv[1])[:2]]}")
    return MD, PNG


if __name__ == "__main__":
    build_report()
