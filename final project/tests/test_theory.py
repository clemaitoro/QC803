"""Task T8: exact and leading-order theory (no circuits involved)."""

import numpy as np
import pytest

from shor_code import theory
from shor_code.code import expected_syndrome, logical_class, lookup_correction, single_qubit_error
from shor_code.noise import CHANNELS


@pytest.mark.parametrize("p", [0.001, 0.03, 0.1, 0.3])
def test_probabilities_sum_to_one_and_closed_forms(p):
    for channel, to_probs in CHANNELS.items():
        assert np.isclose(sum(theory.exact_logical_probs(*to_probs(p)).values()), 1)
    assert np.isclose(theory.exact_logical_error_rate(p, 0, 0), theory.pure_x_rate(p))
    assert np.isclose(theory.exact_logical_error_rate(0, 0, p), theory.pure_z_rate(p))


@pytest.mark.parametrize("channel, coefficient", [("depolarizing", 16), ("X", 9), ("Z", 27), ("Y", 36)])
def test_small_p_coefficients(channel, coefficient):
    p = 1e-4
    ratio = theory.exact_logical_error_rate(*CHANNELS[channel](p)) / p**2
    assert ratio == pytest.approx(coefficient, rel=0.01)
    assert theory.leading_order_rate(*CHANNELS[channel](1.0)) == coefficient


@pytest.mark.parametrize("channel, value", [("depolarizing", 0.0848), ("X", 0.1351), ("Z", 0.0499), ("Y", 0.0323)])
def test_pseudo_thresholds(channel, value):
    assert theory.pseudo_threshold(channel) == pytest.approx(value, abs=5e-4)


def test_pure_y_vs_ibm_bound():
    for p in np.linspace(0.001, 0.3, 30):
        assert theory.exact_logical_error_rate(0, p, 0) <= theory.ibm_pure_y_bound(p) + 1e-12
    lo, hi = 1e-4, 0.5   # bisection for the IBM bound's break-even point
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if theory.ibm_pure_y_bound(mid) < mid else (lo, mid)
    assert abs(lo - 0.0323) < 1e-3
    assert abs(theory.pseudo_threshold("Y") - 0.0323) < 1e-3


@pytest.mark.parametrize("channel, p, value", [
    ("depolarizing", 0.01, 1.543e-3), ("depolarizing", 0.1, 0.1117),
    ("X", 0.01, 8.93e-4), ("X", 0.1, 0.0794),
    ("Z", 0.01, 2.543e-3), ("Z", 0.1, 0.1496),
    ("Y", 0.01, 3.435e-3), ("Y", 0.1, 0.2229),
])
def test_reference_values(channel, p, value):
    assert theory.exact_logical_error_rate(*CHANNELS[channel](p)) == pytest.approx(value, rel=2e-3)


def test_depolarizing_breakdown_at_p_01():
    probs = theory.exact_logical_probs(0.1 / 3, 0.1 / 3, 0.1 / 3)
    assert probs["X"] == pytest.approx(0.0744, abs=1e-4)
    assert probs["Y"] == pytest.approx(0.0063, abs=1e-4)
    assert probs["Z"] == pytest.approx(0.0309, abs=1e-4)


@pytest.mark.parametrize("q", [0.0, 0.01, 0.1, 0.4])
def test_majority_flip_prob(q):
    assert theory.majority_flip_prob(q, 1) == pytest.approx(q)
    assert theory.majority_flip_prob(q, 3) == pytest.approx(3 * q**2 - 2 * q**3)


@pytest.mark.parametrize("q, rounds", [(-0.1, 3), (1.5, 3), (0.1, 2)])
def test_majority_flip_prob_rejects_invalid_input(q, rounds):
    with pytest.raises(ValueError):
        theory.majority_flip_prob(q, rounds)


def test_leading_order_with_meas_coefficient():
    """48 of the 27 x 8 (single data error, one wrong syndrome bit) pairs fail -> 16 p q_R.

    Pure Pauli algebra: noisy correction from the flipped syndrome, then the
    ideal correction from the residual's syndrome (the final ideal round).
    """
    fails = 0
    for kind in "XYZ":
        for qubit in range(9):
            error = single_qubit_error(kind, qubit)
            for j in range(8):
                s = expected_syndrome(error)
                s[j] ^= 1
                residual = error.compose(lookup_correction(s))
                residual = residual.compose(lookup_correction(expected_syndrome(residual)))
                fails += logical_class(residual) != "I"
    assert fails == 48
    p, q = 0.01, 0.02
    for rounds in (1, 3, 5):
        extra = (theory.leading_order_with_meas(p, q, rounds)
                 - theory.exact_logical_error_rate(p / 3, p / 3, p / 3))
        assert extra == pytest.approx(16 * p * theory.majority_flip_prob(q, rounds))


def test_exact_with_meas():
    """Exact E2 model: q = 0 is code capacity, p = 0 never fails, small p, q -> + 16 p q."""
    for p in (0.01, 0.1):
        assert theory.exact_with_meas(p, 0, 1) == pytest.approx(
            theory.exact_logical_error_rate(p / 3, p / 3, p / 3))
    assert theory.exact_with_meas(0, 0.2, 1) == pytest.approx(0, abs=1e-15)
    p = q = 1e-4
    extra = theory.exact_with_meas(p, q, 1) - theory.exact_logical_error_rate(p / 3, p / 3, p / 3)
    assert extra / (p * q) == pytest.approx(16, rel=0.01)
    # Independent numbers (QA brute-force model over all 4^9 Paulis x 2^8 flips).
    assert theory.exact_with_meas(0.03, 0.2, 1) == pytest.approx(0.08027, abs=1e-5)
    assert theory.exact_with_meas(0.05, 0.05, 3) == pytest.approx(0.03768, abs=1e-5)


@pytest.mark.parametrize("probs", [(-0.1, 0, 0), (0.5, 0.4, 0.2), (float("nan"), 0, 0)])
def test_block_table_rejects_invalid_probabilities(probs):
    with pytest.raises(ValueError):
        theory.block_table(*probs)


@pytest.mark.parametrize("probs", [(0.33, 0.56, 0.11), (1, 0, 0)])
def test_probabilities_summing_to_one_are_accepted(probs):
    """0.33 + 0.56 + 0.11 = 1.0000000000000002 in floating point: still a valid channel.

    Theory, Qiskit circuit and Aer noise channel all use the same 1e-12 tolerance.
    """
    from shor_code.circuits import memory_circuit
    from shor_code.noise import pauli_channel

    assert np.isclose(theory.block_table(*probs).sum(), 1)
    memory_circuit(*probs)    # no ValueError
    pauli_channel(*probs)     # no ValueError
