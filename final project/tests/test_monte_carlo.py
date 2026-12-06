"""Task T7: Monte-Carlo logical error rates from the Qiskit/Aer pipeline agree with theory."""

import csv
from pathlib import Path

import pytest

from shor_code import theory
from shor_code.circuits import memory_circuit
from shor_code.noise import measurement_flip, pauli_channel
from shor_code.simulate import logical_error_rate, logical_pauli_counts, run_counts, standard_error

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("rounds", [1, 3])
def test_noiseless_memory_circuit(rounds):
    qc = memory_circuit(0, 0, 0, rounds=rounds)
    assert logical_pauli_counts(run_counts(qc, 500, 1), qc) == {"I": 500, "X": 0, "Y": 0, "Z": 0}


def test_standard_error():
    # sqrt(0.1 * 0.9 / 100) = 0.03; a rate of 0 has no spread
    assert standard_error(0.1, 100) == pytest.approx(0.03)
    assert standard_error(0.0, 10) == 0


def test_depolarizing_matches_exact_theory():
    p, shots = 0.1, 20_000
    rate, shots, failures, by_type = logical_error_rate(p / 3, p / 3, p / 3, shots, seed=123,
                                                        final_ideal_round=False)
    exact = theory.exact_logical_probs(p / 3, p / 3, p / 3)
    assert abs(rate - (1 - exact["I"])) < 4 * standard_error(rate, shots)
    for kind in "XYZ":
        r = by_type[kind] / shots
        assert abs(r - exact[kind]) < 4 * max(standard_error(r, shots), 1 / shots)


def test_pure_x_and_pure_z_give_one_logical_type():
    # A physical bit-flip failure is a logical Z_L, a phase-flip failure a logical X_L.
    _, _, _, by_type = logical_error_rate(0.1, 0, 0, 3000, seed=5)
    assert by_type["X"] == by_type["Y"] == 0 and by_type["Z"] > 0
    _, _, _, by_type = logical_error_rate(0, 0, 0.1, 3000, seed=6)
    assert by_type["Z"] == by_type["Y"] == 0 and by_type["X"] > 0


def test_unencoded_baseline():
    rate, shots, _, _ = logical_error_rate(0.1 / 3, 0.1 / 3, 0.1 / 3, 20_000, seed=9, encoded=False)
    assert abs(rate - 0.1) < 4 * standard_error(0.1, shots)


def test_asymmetric_channel_matches_exact_theory():
    """A channel with px != py != pz: total rate and each logical class agree with theory."""
    px, py, pz, shots = 0.02, 0.01, 0.06, 20_000
    rate, shots, _, by_type = logical_error_rate(px, py, pz, shots, seed=31, final_ideal_round=False)
    exact = theory.exact_logical_probs(px, py, pz)
    assert abs(rate - (1 - exact["I"])) < 4 * standard_error(1 - exact["I"], shots)
    for kind in "XYZ":
        r = by_type[kind] / shots
        assert abs(r - exact[kind]) < 4 * max(standard_error(exact[kind], shots), 1 / shots)


def test_measurement_errors_match_exact_theory():
    """E2 model, p = q = 0.05, one noisy round + final ideal round: MC vs exact_with_meas."""
    p, q, shots = 0.05, 0.05, 10_000
    rate, shots, _, _ = logical_error_rate(p / 3, p / 3, p / 3, shots, seed=41, meas_flip=q, rounds=1)
    exact = theory.exact_with_meas(p, q, 1)
    assert abs(rate - exact) < 4 * standard_error(exact, shots)


def test_noise_instructions_have_drawing_labels():
    """The noise boxes are labelled for the circuit drawings (not "Quantum_channel")."""
    assert pauli_channel(0.1, 0.1, 0.1).label == "Pauli ch."
    assert measurement_flip(0.1).label == "meas. flip"


def test_stored_seed_point_is_reproduced():
    """A stored E2 point (R = 3 rounds, readout noise) gives exactly the counts in the CSV.

    Guards against changes that should only affect drawings (barrier and noise labels)
    but would change the random draws of Aer.
    """
    with open(Path(__file__).resolve().parent.parent / "data" / "measurement_errors.csv") as f:
        row = next(r for r in csv.DictReader(f) if r["experiment"] == "E2a" and r["rounds"] == "3")
    rate, shots, failures, by_type = logical_error_rate(
        float(row["px"]), float(row["py"]), float(row["pz"]), int(row["shots"]), int(row["seed"]),
        meas_flip=float(row["q"]), rounds=3)
    assert failures == int(row["failures"])
    assert by_type == {k: int(row[f"n_{k}"]) for k in "XYZ"}
