"""Noise models built from qiskit-aer QuantumErrors.

A QuantumError can be appended to a circuit like a gate (qc.append(err, [q])).
AerSimulator then samples one of its Pauli terms independently in every shot,
so a single circuit run with many shots is a Monte-Carlo experiment.
"""

from qiskit_aer.noise import pauli_error


def pauli_channel(px, py, pz):
    """Random Pauli channel: X, Y, Z with probabilities px, py, pz, else identity."""
    p_id = 1.0 - px - py - pz
    if min(px, py, pz) < 0 or p_id < -1e-12:
        raise ValueError(f"invalid Pauli channel probabilities {(px, py, pz)}")
    # to_instruction() turns the QuantumError into a circuit instruction (Aer still
    # samples it as noise); the label only replaces "Quantum_channel" in drawings.
    inst = pauli_error([("X", px), ("Y", py), ("Z", pz), ("I", max(p_id, 0.0))]).to_instruction()
    inst.label = "Pauli ch."
    return inst


def measurement_flip(q):
    """Classical readout error modelled as an X on the ancilla just before it is measured."""
    if not 0 <= q <= 1:
        raise ValueError(f"invalid flip probability {q}")
    inst = pauli_error([("X", q), ("I", 1.0 - q)]).to_instruction()
    inst.label = "meas. flip"   # drawing label only, as in pauli_channel
    return inst


# Channel presets: map a single physical error rate p to (px, py, pz).
CHANNELS = {
    "depolarizing": lambda p: (p / 3, p / 3, p / 3),
    "X": lambda p: (p, 0.0, 0.0),
    "Z": lambda p: (0.0, 0.0, p),
    "Y": lambda p: (0.0, p, 0.0),
}
