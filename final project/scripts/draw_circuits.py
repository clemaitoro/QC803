"""Draw the circuit diagrams for the report with Qiskit's matplotlib drawer.

Usage (from the project directory):
    .venv/Scripts/python scripts/draw_circuits.py
Writes figures/circuits/*.png (dpi 200) and *.pdf.

Main-text figures: F1, F2, F3, F4 (one block + the Z part), F5.
Appendix figures (too wide for the report text width): F2b (full round),
F4_full (all 12 corrections), F5b (memory circuit), F5c (unencoded baseline).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from shor_code.circuits import (apply_correction, encoder, memory_circuit, syndrome_round, x_check,
                                z_check)
from shor_code.code import X_CHECKS, Z_CHECKS

OUT = Path(__file__).resolve().parent.parent / "figures" / "circuits"


def save(qc, name, fold=-1, scale=0.8, plot_barriers=True, idle_wires=True):
    """Draw a circuit with the mpl drawer and save it as PNG and PDF.

    idle_wires=False hides the qubits that no gate touches (e.g. a0..a5 in F3).
    """
    OUT.mkdir(parents=True, exist_ok=True)
    fig = qc.draw("mpl", fold=fold, scale=scale, plot_barriers=plot_barriers, idle_wires=idle_wires)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})  # reproducible bytes
    plt.close(fig)
    print(f"  wrote figures/circuits/{name}.png/.pdf")


def z_checks_circuit():
    """F2: the six Z-type checks, each with its own ancilla, then measurement."""
    d, a, s = QuantumRegister(9, "d"), QuantumRegister(6, "a"), ClassicalRegister(6, "s")
    qc = QuantumCircuit(d, a, s)
    for i, check in enumerate(Z_CHECKS):
        z_check(qc, d, a[i], check)
        qc.barrier()   # drawn invisibly: keeps each check in its own columns
    qc.measure(a, s)
    return qc


def x_checks_circuit():
    """F3: the two X-type checks (H, CX with the ancilla as control, H), then measurement.

    Same 8 ancillas as syndrome_round: the X-checks use a6 and a7 (a0..a5 belong to
    the Z-checks and are hidden in the drawing with idle_wires=False).
    """
    d, a, s = QuantumRegister(9, "d"), QuantumRegister(8, "a"), ClassicalRegister(2, "s")
    qc = QuantumCircuit(d, a, s)
    for j, check in enumerate(X_CHECKS):
        x_check(qc, d, a[6 + j], check)
        qc.barrier()   # drawn invisibly: keeps each check in its own columns
    qc.measure([a[6], a[7]], s)
    return qc


def syndrome_round_circuit():
    """A complete syndrome round (reset, 6 Z-checks, 2 X-checks, measure)."""
    d, a, s = QuantumRegister(9, "d"), QuantumRegister(8, "a"), ClassicalRegister(8, "s")
    qc = QuantumCircuit(d, a, s)
    syndrome_round(qc, d, a, s)
    return qc


def correction_circuit():
    """F4_full (appendix): the 12 classically conditioned corrections (if_test on syndrome bits)."""
    d, s = QuantumRegister(9, "d"), ClassicalRegister(8, "s")
    qc = QuantumCircuit(d, s)
    apply_correction(qc, d, list(s))
    return qc


def correction_one_block_circuit():
    """F4: the 3 X corrections of block B0 and the 3 Z corrections (half of F4_full).

    apply_correction appends its 12 if_test blocks in order: 3 for B0, 3 for B1,
    3 for B2, then the 3 Z corrections. We keep the first 3 and the last 3.
    """
    full = correction_circuit()
    qc = full.copy_empty_like()   # same registers, no gates
    for instruction in full.data[:3] + full.data[9:]:
        qc.append(instruction)
    return qc


def hook_circuit(k=3):
    """F5: first X-check (ancilla a6) with an explicit X fault on its ancilla after k CNOTs."""
    d, a, s = QuantumRegister(9, "d"), QuantumRegister(8, "a"), ClassicalRegister(1, "s")
    qc = QuantumCircuit(d, a, s)
    x_check(qc, d, a[6], X_CHECKS[0], fault=(k, "X"))
    qc.measure(a[6], s[0])
    return qc


def main():
    """Draw every circuit figure."""
    save(encoder(), "F1_encoder")
    save(z_checks_circuit(), "F2_z_checks", plot_barriers=False)
    save(x_checks_circuit(), "F3_x_checks", plot_barriers=False, idle_wires=False)
    save(syndrome_round_circuit(), "F2b_syndrome_round")   # appendix: F2 + F3 in the main text
    # idle_wires=False hides d4, d5, d7, d8, which no kept correction touches.
    save(correction_one_block_circuit(), "F4_correction", scale=0.6, idle_wires=False)
    save(correction_circuit(), "F4_full", scale=0.6)   # appendix; one row: no fold artifacts
    save(hook_circuit(3), "F5_hook_error", idle_wires=False)
    save(memory_circuit(0.01, 0.01, 0.01, rounds=1, final_ideal_round=False),
         "F5b_memory_circuit", fold=55, scale=0.6)   # fold 55 breaks the row at the "correct" barrier
    save(memory_circuit(0.01, 0.01, 0.01, encoded=False), "F5c_unencoded")


if __name__ == "__main__":
    main()
