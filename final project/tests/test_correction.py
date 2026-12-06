"""Tasks T6, T9, T10: active correction, six input states, majority vote."""

import itertools

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from shor_code.circuits import apply_pauli, majority, memory_circuit, single_state_circuit
from shor_code.code import (INPUT_STATES, expected_syndrome, logical_class, lookup_correction,
                            pauli_on, single_qubit_error)
from shor_code.simulate import (SIM, logical_error_rate, logical_pauli_counts, register_values,
                                run_counts, run_single_outcome, syndrome_list)

SINGLE_ERRORS = [(kind, q) for kind in "XYZ" for q in range(9)]


def test_lookup_corrects_every_single_qubit_error():
    """Pure Pauli algebra: correction * error is a stabilizer for all 27 single errors."""
    for kind, q in SINGLE_ERRORS:
        error = single_qubit_error(kind, q)
        residual = lookup_correction(expected_syndrome(error)).compose(error)
        assert logical_class(residual) == "I"


def test_weight_two_failures_count():
    """144 of the 324 weight-2 Paulis are uncorrectable -> p_L ~ 16 p^2 for depolarizing noise."""
    same_block = cross_block = total = 0
    for q1, q2 in itertools.combinations(range(9), 2):
        for k1, k2 in itertools.product("XYZ", repeat=2):
            error = single_qubit_error(k1, q1).compose(single_qubit_error(k2, q2))
            residual = lookup_correction(expected_syndrome(error)).compose(error)
            total += 1
            if logical_class(residual) != "I":
                if q1 // 3 == q2 // 3:
                    same_block += 1
                else:
                    cross_block += 1
    assert total == 324
    assert same_block + cross_block == 144
    assert (same_block, cross_block) == (36, 108)


def _run_label_cases(label):
    """Full Qiskit pipeline for one input state, no error + all 27 single errors, in one Aer run."""
    cases = [[]] + [[e] for e in SINGLE_ERRORS]
    circuits = [single_state_circuit(label, errors) for errors in cases]
    result = SIM.run(circuits, shots=10, seed_simulator=5).result()
    return cases, circuits, [result.get_counts(i) for i in range(len(circuits))]


@pytest.mark.parametrize("label", list(INPUT_STATES))
def test_six_states_every_single_error(label):
    """6 labels x (1 + 27) cases = 168 checks of encode, inject, correct, decode."""
    expected_out = "0" if INPUT_STATES[label][2] == +1 else "1"
    cases, circuits, all_counts = _run_label_cases(label)
    for errors, qc, counts in zip(cases, circuits, all_counts):
        assert len(counts) == 1, (label, errors, counts)
        regs = register_values(next(iter(counts)), qc)
        assert regs["out"] == expected_out, (label, errors)
        assert regs["rest"] == "0" * 8, (label, errors)


def test_distance_three_example():
    """Two X errors in one block (X0 X1) are 'corrected' to X0 X1 X2 = logical Z_L: |+> -> |->."""
    regs = run_single_outcome(single_state_circuit("+", [("X", 0), ("X", 1)]))
    assert regs["out"] == "1"
    assert regs["rest"] == "0" * 8


@pytest.mark.parametrize("rounds", [3, 5])
def test_majority_expr_truth_table(rounds):
    """if_test(majority(bits)) flips a flag qubit exactly when most bits are 1."""
    for pattern in itertools.product([0, 1], repeat=rounds):
        q = QuantumRegister(rounds + 1, "q")
        c = ClassicalRegister(rounds, "c")
        flag = ClassicalRegister(1, "flag")
        qc = QuantumCircuit(q, c, flag)
        for i, b in enumerate(pattern):
            if b:
                qc.x(q[i])
        qc.measure(q[:rounds], c)
        with qc.if_test(majority(list(c))):
            qc.x(q[rounds])
        qc.measure(q[rounds], flag)
        regs = run_single_outcome(qc, shots=5)
        assert int(regs["flag"]) == int(sum(pattern) > rounds // 2), pattern


def _logical_outcomes(**kwargs):
    """Set of logical outcomes seen in 20 shots of a noiseless memory circuit."""
    qc = memory_circuit(0, 0, 0, **kwargs)
    tally = logical_pauli_counts(run_counts(qc, 20, 3), qc)
    return {k for k, n in tally.items() if n}


def test_single_measurement_flip_recovered_by_majority():
    # Data X3 plus a forced X on the ancilla of check Z4Z5 (index 3) just before measurement.
    # One round: syndrome (1,1) -> wrong X4 -> X3X4, final round adds X5 -> X3X4X5 = Z_L.
    x3 = [("X", 3)]
    assert _logical_outcomes(data_errors=x3, rounds=1, fault=(3, 2, "X")) == {"Z"}
    # Flip on check Z3Z4 (index 2) instead: syndrome (0,0), no correction, final round fixes X3.
    assert _logical_outcomes(data_errors=x3, rounds=1, fault=(2, 2, "X")) == {"I"}


@pytest.mark.parametrize("fault_round", [0, 1, 2])
def test_majority_recovers_flip_in_any_round(fault_round):
    """Same X3 + flipped bit 3, but 3 rounds with the flip in ONE of them: majority gives (1,0).

    The flipped bit must show up only in the register of that round, and X3 is corrected.
    """
    qc = memory_circuit(0, 0, 0, rounds=3, data_errors=[("X", 3)], fault=(3, 2, "X"),
                        fault_round=fault_round)
    counts = run_counts(qc, 20, 3)
    assert logical_pauli_counts(counts, qc) == {"I": 20, "X": 0, "Y": 0, "Z": 0}
    regs = register_values(next(iter(counts)), qc)
    for r in range(3):
        assert syndrome_list(regs[f"syn{r}"])[3] == int(r == fault_round)


@pytest.mark.parametrize("fault_round", [0, 1, 2])
@pytest.mark.parametrize("data, fault", [
    ([("X", 3)], (2, 2, "X")),   # Z-check bit 2 reads 1 -> 0 in one round (majority must keep 1)
    ([("Z", 0)], (7, 6, "Z")),   # X-check bit 7 reads 0 -> 1 in one round (Z before final H flips it)
])
def test_majority_corrects_before_final_round(data, fault, fault_round):
    """R = 3, one data error and one flipped syndrome bit in round `fault_round`.

    The majority-voted correction alone must remove the data error, so the
    final ideal round reads 00000000 and the logical outcome is always I.
    The forced fault must really flip its bit, and only in round `fault_round`.
    """
    qc = memory_circuit(0, 0, 0, rounds=3, data_errors=data, fault=fault, fault_round=fault_round)
    counts = run_counts(qc, 20, 3)
    assert logical_pauli_counts(counts, qc)["I"] == 20
    regs = register_values(next(iter(counts)), qc)
    assert regs["synf"] == "0" * 8
    kind, q = data[0]
    clean = expected_syndrome(pauli_on(kind, [q]))[fault[0]]   # bit value without the fault
    for r in range(3):
        assert syndrome_list(regs[f"syn{r}"])[fault[0]] == clean ^ (r == fault_round)


def test_measurement_flip_rate_every_round():
    """p = 0, q = 0.1, R = 3: every syndrome bit of EVERY round reads 1 at rate q (within 4 SE)."""
    q, shots, rounds = 0.1, 3000, 3
    qc = memory_circuit(0, 0, 0, meas_flip=q, rounds=rounds)
    ones = [[0] * 8 for _ in range(rounds)]
    for key, n in run_counts(qc, shots, 19).items():
        regs = register_values(key, qc)
        for r in range(rounds):
            for i, b in enumerate(syndrome_list(regs[f"syn{r}"])):
                ones[r][i] += n * b
    se = (q * (1 - q) / shots) ** 0.5
    for r in range(rounds):
        for i in range(8):
            assert abs(ones[r][i] / shots - q) < 4 * se, (r, i, ones[r][i] / shots)


def test_measurement_flip_rate_on_every_ancilla():
    """p = 0, flip probability q: each of the 8 syndrome bits (Z- and X-checks) reads 1 at rate q."""
    q, shots = 0.1, 4000
    qc = memory_circuit(0, 0, 0, meas_flip=q, rounds=1)
    ones = [0] * 8
    for key, n in run_counts(qc, shots, 17).items():
        bits = syndrome_list(register_values(key, qc)["syn0"])
        for i in range(8):
            ones[i] += n * bits[i]
    se = (q * (1 - q) / shots) ** 0.5
    for i in range(8):
        assert abs(ones[i] / shots - q) < 4 * se, (i, ones[i] / shots)


@pytest.mark.parametrize("kwargs", [
    {"px": -0.1, "py": 0, "pz": 0},                       # negative probability
    {"px": 0.5, "py": 0.4, "pz": 0.2},                    # px + py + pz > 1
    {"px": float("nan"), "py": 0, "pz": 0},               # NaN would give a noiseless run
    {"px": 0, "py": 0, "pz": 0, "meas_flip": 1.5},        # flip probability > 1
    {"px": 0, "py": 0, "pz": 0, "fault": (8, 0, "X")},    # no check 8
    {"px": 0, "py": 0, "pz": 0, "fault": (0, 3, "X")},    # Z-check has only 2 CNOTs
    {"px": 0, "py": 0, "pz": 0, "fault": (0, 0, "X"), "rounds": 1, "fault_round": 1},
    {"px": 0, "py": 0, "pz": 0, "rounds": 2},             # even: majority vote undefined
    {"px": 0, "py": 0, "pz": 0, "rounds": 0},             # no round at all
    {"px": 0, "py": 0, "pz": 0, "fault": (6, 1.5, "X")},  # fault position must be an integer
    {"px": 0, "py": 0, "pz": 0, "fault": (6, 2, "X"), "rounds": 3, "fault_round": 0.5},  # no round 0.5
    {"px": 0, "py": 0, "pz": 0, "data_errors": [("X", 9)]},    # no qubit d9
    {"px": 0, "py": 0, "pz": 0, "data_errors": [("X", -1)]},   # would silently hit d8
    {"px": 0, "py": 0, "pz": 0, "encoded": False, "data_errors": [("X", 1)]},   # 1 qubit only
])
def test_memory_circuit_rejects_invalid_input(kwargs):
    with pytest.raises(ValueError):
        memory_circuit(**kwargs)


def test_memory_circuit_accepts_numpy_integer_fault_position():
    """k = np.int64(2) (e.g. from a numpy loop) is a valid position: the fault gate is added once."""
    qc = memory_circuit(0, 0, 0, fault=(6, np.int64(2), "X"))
    faults = [inst for inst in qc.data if inst.operation.label == "X fault"]
    assert len(faults) == 1


@pytest.mark.parametrize("kwargs", [
    {"rounds": 2},                    # even: majority vote undefined
    {"rounds": 0},                    # no round at all
    {"errors": [("X", 9)]},           # no qubit d9
    {"errors": [("Z", -1)]},          # would silently hit d8
])
def test_single_state_circuit_rejects_invalid_input(kwargs):
    with pytest.raises(ValueError):
        single_state_circuit("0", **kwargs)


def test_apply_pauli_rejects_unknown_letter():
    qc = QuantumCircuit(1)
    with pytest.raises(ValueError):
        apply_pauli(qc, 0, "W")


def test_logical_class_rejects_error_outside_code_space():
    with pytest.raises(ValueError):
        logical_class(single_qubit_error("X", 0))


def test_measurement_noise_only_is_harmless_with_final_round():
    rate, _, failures, _ = logical_error_rate(0, 0, 0, 2000, 7, meas_flip=0.2, rounds=1)
    assert failures == 0
    rate, _, failures, _ = logical_error_rate(0, 0, 0, 2000, 7, meas_flip=0.2, rounds=1,
                                              final_ideal_round=False)
    assert failures > 0
