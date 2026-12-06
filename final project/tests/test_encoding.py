"""Tasks T1/T2: the encoder produces the Shor code states, fixed by all 8 stabilizers."""

import numpy as np
import pytest
from qiskit.quantum_info import Pauli, Statevector

from shor_code.code import INPUT_STATES, LOGICAL_X, LOGICAL_Z, STABILIZERS, pauli_on


def ghz_block(sign):
    """(|000> + sign |111>) / sqrt(2) as a 3-qubit Statevector."""
    return (Statevector.from_label("000") + sign * Statevector.from_label("111")) / np.sqrt(2)


def test_logical_zero_matches_definition(logical_states):
    block = ghz_block(+1)
    assert logical_states["0"].equiv(block.tensor(block).tensor(block))


def test_logical_one_matches_definition(logical_states):
    block = ghz_block(-1)
    assert logical_states["1"].equiv(block.tensor(block).tensor(block))


@pytest.mark.parametrize("label", ["0", "1"])
@pytest.mark.parametrize("index", range(8))
def test_stabilizers_fix_logical_basis(logical_states, label, index):
    state, stabilizer = logical_states[label], STABILIZERS[index]
    assert np.isclose(state.expectation_value(stabilizer), 1, atol=1e-9)
    assert state.evolve(stabilizer).equiv(state)


def test_stabilizers_commute_and_are_independent():
    for a in STABILIZERS:
        for b in STABILIZERS:
            assert a.commutes(b)
    # Independence: the 8 binary symplectic vectors (x | z) have rank 8 over GF(2).
    rows = np.array([np.concatenate([s.x, s.z]) for s in STABILIZERS], dtype=int)
    rank = 0
    for col in range(rows.shape[1]):
        pivot = [r for r in range(rank, len(rows)) if rows[r, col]]
        if not pivot:
            continue
        rows[[rank, pivot[0]]] = rows[[pivot[0], rank]]
        for r in range(len(rows)):
            if r != rank and rows[r, col]:
                rows[r] ^= rows[rank]
        rank += 1
    assert rank == 8


def test_logical_operators(logical_states):
    zero, one = logical_states["0"], logical_states["1"]
    assert zero.evolve(LOGICAL_X).equiv(one)
    assert np.isclose(zero.expectation_value(LOGICAL_Z), 1)
    assert np.isclose(one.expectation_value(LOGICAL_Z), -1)
    for s in STABILIZERS:
        assert LOGICAL_X.commutes(s) and LOGICAL_Z.commutes(s)
    assert LOGICAL_X.anticommutes(LOGICAL_Z)
    # Z^9 acts like X_L and X^9 acts like Z_L on the code space.
    z_all, x_all = pauli_on("Z", range(9)), pauli_on("X", range(9))
    assert zero.evolve(z_all).equiv(one)
    for state in (zero, one):
        assert np.isclose(state.expectation_value(x_all), state.expectation_value(LOGICAL_Z))


@pytest.mark.parametrize("label", list(INPUT_STATES))
def test_six_encoded_eigenstates(stabilizer_state, label):
    _, basis, sign = INPUT_STATES[label]
    # Y_L = i X_L Z_L; Pauli.dot multiplies operators and keeps track of the phase.
    y_l = (LOGICAL_X.dot(LOGICAL_Z)) * 1j
    y_l = Pauli(y_l)
    logical = {"X": LOGICAL_X, "Y": y_l, "Z": LOGICAL_Z}
    state = stabilizer_state(label)
    for kind, op in logical.items():
        expected = sign if kind == basis else 0
        assert np.isclose(state.expectation_value(op), expected)
