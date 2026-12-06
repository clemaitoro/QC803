"""Task T11: ancilla faults (hook errors) and their propagation, checked with Pauli.evolve and Aer."""

import itertools

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Pauli

from shor_code.circuits import syndrome_round, x_check, z_check
from shor_code.code import STABILIZERS, LOGICAL_X, X_CHECKS, Z_CHECKS, logical_class, pauli_on
from shor_code.propagation import (aer_logical_outcome, decode_after_fault, propagate_fault,
                                   x_check_fault_table, z_check_fault_table)

X_CHECK_0 = 6   # global index of the first X-check (X0..X5)

# Data error left by an X on the ancilla after k CNOTs (table in the PRD, sec. 4.3).
EXPECTED = [range(0, 6), range(1, 6), range(2, 6), range(3, 6), range(4, 6), range(5, 6), []]


@pytest.mark.parametrize("k", range(7))
def test_x_check_fault_propagation(k):
    data_error, flipped = propagate_fault(X_CHECK_0, k, "X")
    assert data_error.equiv(pauli_on("X", EXPECTED[k]))
    assert not flipped   # X on the control becomes Z after the last H: outcome unchanged


@pytest.mark.parametrize("check_index", [0, 6, 7])
@pytest.mark.parametrize("pauli", ["X", "Z"])
def test_propagation_matches_real_check_circuit(check_index, pauli):
    """propagate_fault (own copy of the CNOT order in rest_of_check) agrees with the REAL
    Qiskit x_check / z_check: push the fault through the gates that follow it there."""
    check = (Z_CHECKS + X_CHECKS)[check_index]
    builder = z_check if check_index < len(Z_CHECKS) else x_check
    for k in range(len(check) + 1):
        d, a = QuantumRegister(9, "d"), QuantumRegister(1, "a")   # ancilla = qubit 9
        qc = QuantumCircuit(d, a)
        builder(qc, d, a[0], check, fault=(k, pauli))
        labels = [inst.operation.label for inst in qc.data]
        after_fault = qc.copy_empty_like()
        for inst in qc.data[labels.index(f"{pauli} fault") + 1:]:   # gates after the injected Pauli
            after_fault.append(inst)
        pushed = Pauli(pauli + "I" * 9).evolve(after_fault, frame="s")   # label: qubit 9 leftmost
        data_error, flipped = propagate_fault(check_index, k, pauli)
        assert Pauli((pushed.z[:9], pushed.x[:9])).equiv(data_error), (check_index, pauli, k)
        assert bool(pushed.x[9]) == flipped, (check_index, pauli, k)


def test_hook_residuals():
    k0, _ = propagate_fault(X_CHECK_0, 0, "X")
    assert logical_class(k0) == "I"                       # X0..X5 is a stabilizer
    assert k0.equiv(STABILIZERS[X_CHECK_0])               # X0..X5 itself
    k3, _ = propagate_fault(X_CHECK_0, 3, "X")
    assert all(k3.commutes(s) for s in STABILIZERS)       # undetectable ...
    assert k3.anticommutes(LOGICAL_X)                     # ... and logical
    assert logical_class(k3) == "Z"


def test_x_check_table_three_of_seven_fail_in_aer():
    rows = x_check_fault_table(check=0, pauli="X")
    for row in rows:
        assert row["logical_aer"] == row["logical_predicted"]
        assert row["logical_aer"] == ("Z" if row["k"] in (2, 3, 4) else "I")
    assert sum(r["logical_aer"] != "I" for r in rows) == 3


def test_hook_weight_up_to_stabilizers():
    """Weight up to stabilizers is 0,1,2,3,2,1,0; the failing positions are exactly those with >= 2."""
    rows = x_check_fault_table(check=0, pauli="X", verify=False)
    assert [r["weight_mod_stab"] for r in rows] == [0, 1, 2, 3, 2, 1, 0]
    failing = [r["k"] for r in rows if r["logical_predicted"] != "I"]
    assert failing == [r["k"] for r in rows if r["weight_mod_stab"] >= 2] == [2, 3, 4]


def test_z_check_faults_are_harmless():
    # Z on the ancilla between the two CNOTs -> a single Z on d1, corrected (outcome I).
    data_error, flipped = propagate_fault(0, 1, "Z")
    assert data_error.equiv(pauli_on("Z", [1])) and not flipped
    assert aer_logical_outcome(0, 1, "Z") == "I"
    # X on the ancilla -> only the syndrome bit flips; data untouched.
    data_error, flipped = propagate_fault(0, 1, "X")
    assert data_error.equiv(pauli_on("I", [])) and flipped
    for row in z_check_fault_table(check=0):
        assert row["weight"] <= 2 and row["logical_aer"] == "I"


def test_decode_after_fault_uses_the_faulty_round_syndrome():
    # Check 0 (Z0Z1) is measured before the fault, so in the faulty round only Z1Z2 sees X1:
    # the faulty-round syndrome applies a wrong X2, then the ideal round completes X0X1X2 = Z_L.
    assert decode_after_fault(0, pauli_on("X", [1]), False) == "Z"


def test_no_cnot_order_makes_the_x_check_fault_tolerant():
    """All 720 orders of the 6 CNOTs: k = 3 always fails; the best order fails at 1 of 7 positions.

    An X on the ancilla after k CNOTs spreads to the data qubits of the remaining CNOTs.
    """
    failing = {}
    for order in itertools.permutations(X_CHECKS[0]):
        failing[order] = [k for k in range(7)
                          if decode_after_fault(X_CHECK_0, pauli_on("X", order[k:]), False) != "I"]
    assert failing[(0, 1, 2, 3, 4, 5)] == [2, 3, 4]      # the order used in x_check
    assert failing[(0, 3, 1, 4, 2, 5)] == [3]            # interleaving the two blocks
    assert min(len(f) for f in failing.values()) == 1
    assert all(3 in f for f in failing.values())


def test_harmless_faults_agree_with_aer():
    """Z-check faults and Z faults on the X-check ancilla: prediction and Aer both give I."""
    rows = z_check_fault_table(check=0) + x_check_fault_table(check=0, pauli="Z")
    for row in rows:
        assert row["logical_predicted"] == row["logical_aer"] == "I", row


@pytest.mark.parametrize("pauli", ["X", "Z"])
def test_fault_gate_is_labelled_with_its_pauli(pauli):
    """The fault box in drawings names the Pauli (label only, the gate is still that Pauli)."""
    d, a, s = QuantumRegister(9, "d"), QuantumRegister(8, "a"), ClassicalRegister(8, "s")
    qc = QuantumCircuit(d, a, s)
    syndrome_round(qc, d, a, s, fault=(X_CHECK_0, 3, pauli))
    faults = [inst.operation for inst in qc.data if inst.operation.label == f"{pauli} fault"]
    assert len(faults) == 1 and faults[0].name == pauli.lower()


def test_f12_legend_swatches_look_like_the_bars():
    """F12 legend: the solid / hatched swatches are white with a black edge (no bar is grey)."""
    from matplotlib.colors import to_rgba
    from shor_code.plotting import plot_hook_table

    fig = plot_hook_table(x_check_fault_table(check=0, pauli="X"))
    legend = fig.axes[0].get_legend()
    handles = dict(zip([t.get_text() for t in legend.get_texts()], legend.legend_handles))
    solid = handles["solid bar: raw weight"]
    hatched = handles["hatched bar: weight up to stabilizers"]
    for swatch in (solid, hatched):
        assert swatch.get_facecolor() == to_rgba("white")
        assert swatch.get_edgecolor() == to_rgba("black")
    assert not solid.get_hatch() and hatched.get_hatch() == "//"
