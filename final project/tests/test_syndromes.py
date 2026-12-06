"""Tasks T3-T5: ancilla syndrome circuits flip exactly the anticommuting checks (Aer)."""

import pytest

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from shor_code.circuits import single_state_circuit, syndrome_round
from shor_code.code import expected_syndrome, single_qubit_error
from shor_code.simulate import run_single_outcome, syndrome_list

# Hand-written expectations from the lookup table (Z-check bits s0..s5).
X_TABLE = ["100000", "110000", "010000", "001000", "001100", "000100", "000010", "000011", "000001"]
# X-check bits (s6, s7) for a Z error in block B0, B1, B2.
Z_TABLE = {0: "10", 1: "11", 2: "01"}


def measured_syndrome(label, errors, rounds=1):
    """Run the pipeline once (20 shots, all identical) and return the 8-bit syndrome string(s)."""
    regs = run_single_outcome(single_state_circuit(label, errors, rounds), shots=20)
    return ["".join(map(str, syndrome_list(regs[f"syn{r}"]))) for r in range(rounds)]


@pytest.mark.parametrize("label", ["0", "+", "+i"])
def test_no_error_gives_trivial_syndrome(label):
    assert measured_syndrome(label, []) == ["00000000"]


@pytest.mark.parametrize("qubit", range(9))
def test_single_x_flips_exactly_anticommuting_z_checks(qubit):
    syndrome = measured_syndrome("0", [("X", qubit)])[0]
    predicted = "".join(map(str, expected_syndrome(single_qubit_error("X", qubit))))
    assert syndrome == predicted
    assert syndrome[:6] == X_TABLE[qubit]
    assert syndrome[6:] == "00"


@pytest.mark.parametrize("qubit", range(9))
def test_single_z_flips_exactly_anticommuting_x_checks(qubit):
    syndrome = measured_syndrome("0", [("Z", qubit)])[0]
    predicted = "".join(map(str, expected_syndrome(single_qubit_error("Z", qubit))))
    assert syndrome == predicted
    assert syndrome[:6] == "000000"
    assert syndrome[6:] == Z_TABLE[qubit // 3]


def test_z_errors_in_one_block_share_a_syndrome():
    """Degeneracy: Z0, Z1, Z2 cannot be told apart (and need not be)."""
    syndromes = {measured_syndrome("0", [("Z", q)])[0] for q in (0, 1, 2)}
    assert syndromes == {"00000010"}


@pytest.mark.parametrize("qubit", range(9))
def test_single_y_flips_both_types(qubit):
    syndrome = measured_syndrome("0", [("Y", qubit)])[0]
    assert syndrome[:6] == X_TABLE[qubit]
    assert syndrome[6:] == Z_TABLE[qubit // 3]


@pytest.mark.parametrize("label", ["0", "1", "+", "-", "+i", "-i"])
def test_syndrome_does_not_depend_on_logical_state(label):
    assert measured_syndrome(label, [("X", 4)]) == ["00110000"]
    assert measured_syndrome(label, [("Z", 7)]) == ["00000001"]


def test_repeated_rounds_give_same_syndrome():
    """Ancillas are reset every round, so a static error gives the same syndrome each round."""
    assert measured_syndrome("+", [("Y", 4)], rounds=3) == ["00110011"] * 3


def test_syndrome_round_barriers_mark_the_steps():
    """The labelled barriers are in step order, and every measurement comes after "measure".

    Barriers only label the drawing; the measurements must not move.
    """
    d, a, s = QuantumRegister(9, "d"), QuantumRegister(8, "a"), ClassicalRegister(8, "s")
    qc = QuantumCircuit(d, a, s)
    syndrome_round(qc, d, a, s, meas_flip=0.1)
    names = [inst.operation.name for inst in qc.data]
    labels = [inst.operation.label for inst in qc.data if inst.operation.name == "barrier"]
    assert labels == ["Z-checks", "X-checks", "measure"]
    last = max(i for i, inst in enumerate(qc.data) if inst.operation.name == "barrier")
    after_measure_barrier = qc.data[last + 1:]
    assert sum(inst.operation.name == "measure" for inst in after_measure_barrier) == 8
    assert names.count("measure") == 8
    # The readout noise sits between the "measure" barrier and the measurements.
    assert [inst.operation.label for inst in after_measure_barrier[:8]] == ["meas. flip"] * 8
