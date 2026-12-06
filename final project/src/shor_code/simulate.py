"""Running circuits on qiskit-aer and turning counts into logical error rates."""

import math

from qiskit_aer import AerSimulator

from .circuits import memory_circuit

# Always the stabilizer method: our circuits are Clifford (plus resets,
# mid-circuit measurements and if_test), and it handles 18 qubits instantly.
SIM = AerSimulator(method="stabilizer")

# Bell readout: (ref bit a, d0 bit b) -> logical Pauli left on the logical qubit.
BELL_OUTCOME = {(0, 0): "I", (0, 1): "X", (1, 0): "Z", (1, 1): "Y"}


def run_counts(qc, shots, seed):
    """Run a circuit on the Aer stabilizer simulator and return its counts dict.

    Note: for our circuits Aer seeds shot i with seed + i. This holds because they
    contain mid-circuit measurements and if_test, so Aer runs the shots one by one
    (a circuit with only final measurements is sampled differently). Different
    data points should therefore use well-separated seeds (see point_seed in
    scripts/run_experiments.py).
    """
    result = SIM.run(qc, shots=shots, seed_simulator=seed).result()
    return result.get_counts()


def register_values(key, qc):
    """Split a counts key into {register name: bit string}.

    Qiskit writes the registers in REVERSE order of creation, separated by
    spaces, and inside each register bit 0 is the RIGHTMOST character.
    """
    parts = key.split()[::-1]
    return {reg.name: bits for reg, bits in zip(qc.cregs, parts)}


def bit(bits, i):
    """Bit i (0 = least significant) of a register bit string."""
    return int(bits[-1 - i])


def syndrome_list(bits):
    """8-bit syndrome register string -> list [s0, ..., s7] in stabilizer order."""
    return [bit(bits, i) for i in range(len(bits))]


def run_single_outcome(qc, shots=10, seed=1):
    """Run a deterministic (noise-free) circuit and return {register: bits} of its one outcome.

    Raises a ValueError if different shots give different results.
    """
    counts = run_counts(qc, shots, seed)
    if len(counts) != 1:
        raise ValueError(f"expected a deterministic outcome, got {counts}")
    return register_values(next(iter(counts)), qc)


def logical_pauli_counts(counts, qc):
    """Tally the Bell readout into counts of the logical Paulis I, X, Y, Z."""
    tally = {"I": 0, "X": 0, "Y": 0, "Z": 0}
    for key, n in counts.items():
        bell = register_values(key, qc)["bell"]
        tally[BELL_OUTCOME[(bit(bell, 0), bit(bell, 1))]] += n
    return tally


def logical_error_rate(px, py, pz, shots, seed, meas_flip=0.0, rounds=1,
                       encoded=True, final_ideal_round=True):
    """Monte-Carlo estimate of the logical error rate p_L = P(X_L) + P(Y_L) + P(Z_L).

    Returns (rate, shots, failures, {"X": n_X, "Y": n_Y, "Z": n_Z}),
    the same first three entries as the Lab 3.3 helper.
    """
    qc = memory_circuit(px, py, pz, meas_flip=meas_flip, rounds=rounds,
                        final_ideal_round=final_ideal_round, encoded=encoded)
    tally = logical_pauli_counts(run_counts(qc, shots, seed), qc)
    failures = shots - tally["I"]
    return failures / shots, shots, failures, {k: tally[k] for k in "XYZ"}


def standard_error(rate, shots):
    """Binomial standard error sqrt(r (1 - r) / N) of an estimated rate."""
    return math.sqrt(rate * (1 - rate) / shots)
