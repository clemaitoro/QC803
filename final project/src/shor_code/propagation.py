"""Ancilla faults during syndrome extraction and how they spread to the data.

Same idea as the Pauli-pushing exercise of Lab 2.5: a Pauli P inserted before
a Clifford circuit U is equivalent to U P U^dagger after it. We push one
ancilla Pauli through the rest of its check with Pauli.evolve(frame="s"),
then work out what the decoder does with the resulting data error, and
finally confirm the prediction with a full Aer simulation.
"""

import itertools

from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli

from .circuits import memory_circuit
from .code import (STABILIZERS, X_CHECKS, Z_CHECKS, expected_syndrome, logical_class,
                   lookup_correction, pauli_to_str)
from .simulate import logical_pauli_counts, run_counts

ANC = 9  # index of the ancilla in the 10-qubit propagation circuits below


def rest_of_check(check_index, k):
    """The gates of a check that come AFTER its k-th CNOT (data 0..8, ancilla = qubit 9)."""
    qc = QuantumCircuit(10)
    if check_index < len(Z_CHECKS):
        for q in Z_CHECKS[check_index][k:]:
            qc.cx(q, ANC)                       # Z-check: ancilla is the target
    else:
        for q in X_CHECKS[check_index - len(Z_CHECKS)][k:]:
            qc.cx(ANC, q)                       # X-check: ancilla is the control
        qc.h(ANC)
    return qc


def propagate_fault(check_index, k, pauli):
    """Push a Pauli on the ancilla (after k CNOTs) to the end of the check.

    Returns (data_error, outcome_flipped): the 9-qubit Pauli left on the data
    and whether the ancilla measurement result is flipped (X part on the ancilla).
    """
    fault = Pauli("I" * (9 - ANC) + pauli + "I" * ANC)   # label: qubit 9 is the leftmost
    after = fault.evolve(rest_of_check(check_index, k), frame="s")
    data_error = Pauli((after.z[:9], after.x[:9]))
    return data_error, bool(after.x[ANC])


def weight(pauli):
    """Number of qubits on which a Pauli acts non-trivially."""
    return sum(1 for q in range(pauli.num_qubits) if pauli.x[q] or pauli.z[q])


def weight_mod_stabilizers(pauli):
    """Smallest weight of pauli * S over all 2^8 = 256 products S of the 8 stabilizers.

    Multiplying by a stabilizer does not change what the error does to the code
    state, so this is the 'real' size of the error.
    Every error of weight <= 1 up to stabilizers is always corrected (distance 3).
    Some heavier errors are corrected too, e.g. one X per block, but not >= 2 X's in an odd number of blocks.
    For the X-type hook errors only the two X-stabilizers can lower the weight.
    """
    best = weight(pauli)
    for choice in itertools.product((0, 1), repeat=len(STABILIZERS)):
        product = pauli
        for use, stabilizer in zip(choice, STABILIZERS):
            if use:
                product = product.compose(stabilizer)
        best = min(best, weight(product))
    return best


def decode_after_fault(check_index, data_error, outcome_flipped):
    """Logical effect of a fault: faulty round + correction, then ideal round + correction.

    In the faulty round, checks measured before the faulty one see nothing,
    the faulty check only sees its own flip, and later checks see the new data error.
    """
    seen = expected_syndrome(data_error)
    syndrome1 = [seen[i] if i > check_index else 0 for i in range(8)]
    syndrome1[check_index] = int(outcome_flipped)
    residual = data_error.compose(lookup_correction(syndrome1))
    residual = residual.compose(lookup_correction(expected_syndrome(residual)))
    return logical_class(residual)


def aer_logical_outcome(check_index, k, pauli, shots=50, seed=11):
    """Run the full Qiskit memory circuit with only this fault; return the logical outcome(s)."""
    qc = memory_circuit(0, 0, 0, rounds=1, final_ideal_round=True, fault=(check_index, k, pauli))
    tally = logical_pauli_counts(run_counts(qc, shots, seed), qc)
    seen = [name for name, n in tally.items() if n > 0]
    return "/".join(seen)


def fault_table(check_index, pauli, verify=True):
    """One row per fault position k: propagated data error, its weight and the logical outcome."""
    n_cnots = len((Z_CHECKS + X_CHECKS)[check_index])
    rows = []
    for k in range(n_cnots + 1):
        data_error, flipped = propagate_fault(check_index, k, pauli)
        row = {
            "check": check_index,
            "fault": pauli,
            "k": k,
            "data_error": pauli_to_str(data_error),
            "weight": weight(data_error),
            "weight_mod_stab": weight_mod_stabilizers(data_error),
            "outcome_flipped": int(flipped),
            "logical_predicted": decode_after_fault(check_index, data_error, flipped),
        }
        if verify:
            row["logical_aer"] = aer_logical_outcome(check_index, k, pauli)
        rows.append(row)
    return rows


def x_check_fault_table(check=0, pauli="X", verify=True):
    """Fault table for X-type check `check` (0 or 1): the hook-error example."""
    return fault_table(len(Z_CHECKS) + check, pauli, verify)


def z_check_fault_table(check=0, verify=True):
    """Fault tables for Z-type check `check` (0..5), X and Z faults on its ancilla."""
    return fault_table(check, "X", verify) + fault_table(check, "Z", verify)

