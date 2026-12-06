"""Qiskit circuit builders for the Shor code.

Every quantum step of the project lives here as a QuantumCircuit:
state preparation, encoding, error injection, ancilla-based syndrome
extraction, active correction (mid-circuit measurement + if_test),
decoding and logical readout.

Register names used everywhere:
    "ref"  1 reference qubit (Bell-pair readout, memory_circuit only)
    "d"    9 data qubits d0..d8
    "a"    8 ancillas: a0..a5 for the Z-checks, a6, a7 for the X-checks
All gates are Clifford, so AerSimulator(method="stabilizer") can run everything.
"""

import itertools

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.classical import expr
from qiskit.circuit.library import XGate, YGate, ZGate

from .code import BLOCKS, INPUT_STATES, X_CHECKS, Z_CHECKS
from .noise import measurement_flip, pauli_channel


# ----------------------------------------------------------------------------
# Encoding and single-qubit helpers
# ----------------------------------------------------------------------------

def encoder():
    """9-qubit encoder: logical input on qubit 0, qubits 1..8 start in |0>.

    Step 1 (outer phase-flip code): copy qubit 0 to the first qubit of each
    block with CNOTs, then H on 0, 3, 6 turns |000> / |111> into |+++> / |--->.
    Step 2 (inner bit-flip code): inside each block copy the first qubit to
    the other two, so |+> -> (|000>+|111>)/sqrt2 and |-> -> (|000>-|111>)/sqrt2.
    """
    qc = QuantumCircuit(QuantumRegister(9, "d"), name="encode")
    qc.cx(0, 3)
    qc.cx(0, 6)
    for first, second, third in BLOCKS:
        qc.h(first)
    for first, second, third in BLOCKS:
        qc.cx(first, second)
        qc.cx(first, third)
    return qc


def decoder():
    """Inverse of the encoder: maps the code space back to (input on d0) x |0...0>."""
    dec = encoder().inverse()
    dec.name = "decode"
    return dec


def prepare_input(qc, qubit, label):
    """Prepare one of the six Pauli eigenstates ("0","1","+","-","+i","-i") from |0>."""
    gates, _, _ = INPUT_STATES[label]
    for gate in gates:
        getattr(qc, gate)(qubit)


def rotate_to_z_basis(qc, qubit, label):
    """Rotate so that a Z measurement measures the Pauli the input state is an eigenstate of.

    X basis: H.  Y basis: Sdg then H.  After this, eigenvalue +1 reads 0 and -1 reads 1.
    """
    basis = INPUT_STATES[label][1]
    if basis == "X":
        qc.h(qubit)
    elif basis == "Y":
        qc.sdg(qubit)
        qc.h(qubit)


def apply_pauli(qc, qubit, kind, label=None):
    """Deterministically inject a Pauli gate ('X', 'Y', 'Z' or 'I') on a qubit."""
    if kind not in ("I", "X", "Y", "Z"):
        raise ValueError(f"unknown Pauli {kind!r}: use 'I', 'X', 'Y' or 'Z'")
    gates = {"X": XGate, "Y": YGate, "Z": ZGate}
    if kind != "I":
        qc.append(gates[kind](label=label), [qubit])


# ----------------------------------------------------------------------------
# Syndrome extraction with ancillas
# ----------------------------------------------------------------------------

def _maybe_fault(qc, ancilla, fault, position):
    """Insert the explicit ancilla fault (k, pauli) if we are at CNOT position k."""
    if fault is not None and fault[0] == position:
        apply_pauli(qc, ancilla, fault[1], label=f"{fault[1]} fault")   # label is for drawings only


def z_check(qc, data, ancilla, check, fault=None):
    """Measure a Z-type check Z_i Z_j onto an ancilla prepared in |0>.

    Each CX(data -> ancilla) adds the data qubit's Z-parity to the ancilla,
    so the ancilla ends in |1> iff an odd number of the data qubits are flipped.
    fault = (k, pauli) inserts a Pauli on the ancilla after k of the CNOTs.
    """
    for k, q in enumerate(check):
        _maybe_fault(qc, ancilla, fault, k)
        qc.cx(data[q], ancilla)
    _maybe_fault(qc, ancilla, fault, len(check))


def x_check(qc, data, ancilla, check, fault=None):
    """Measure an X-type check X^{(x)6} with an ancilla (H, CX ancilla -> data, H).

    The ancilla in |+> is the CONTROL of the CNOTs (phase kickback): the
    final H maps it to |1> iff the data state is in the -1 eigenspace.
    fault = (k, pauli) inserts a Pauli on the ancilla after k of the CNOTs.
    """
    qc.h(ancilla)
    for k, q in enumerate(check):
        _maybe_fault(qc, ancilla, fault, k)
        qc.cx(ancilla, data[q])
    _maybe_fault(qc, ancilla, fault, len(check))
    qc.h(ancilla)


def syndrome_round(qc, data, anc, bits, meas_flip=0.0, fault=None):
    """One full round of syndrome extraction into the 8 classical bits `bits`.

    Order: reset ancillas, 6 Z-checks, 2 X-checks, (optional readout noise), measure.
    The labelled barriers only mark these steps in circuit drawings; they do not
    change the simulation.
    meas_flip: probability q of an X on each ancilla just before measurement.
    fault = (check_index, k, pauli): one explicit Pauli on the ancilla of check
    `check_index` (0..5 Z-checks, 6..7 X-checks) after k of its CNOTs.
    """
    if fault is not None:
        check_index, k, _ = fault
        # Range membership rejects non-integers such as k = 1.5 and accepts numpy integers (np.int64).
        if check_index not in range(8) or k not in range(len((Z_CHECKS + X_CHECKS)[check_index]) + 1):
            raise ValueError(f"invalid fault {fault}: check_index 0..7, k 0..len(check) (integers)")
    qc.reset(anc)
    qc.barrier(label="Z-checks")
    for i, check in enumerate(Z_CHECKS):
        local = fault[1:] if fault is not None and fault[0] == i else None
        z_check(qc, data, anc[i], check, local)
    qc.barrier(label="X-checks")
    for j, check in enumerate(X_CHECKS):
        i = len(Z_CHECKS) + j
        local = fault[1:] if fault is not None and fault[0] == i else None
        x_check(qc, data, anc[i], check, local)
    qc.barrier(label="measure")
    if meas_flip > 0:
        for a in anc:
            qc.append(measurement_flip(meas_flip), [a])
    qc.measure(anc, bits)


# ----------------------------------------------------------------------------
# Classical processing inside the circuit: majority vote and correction
# ----------------------------------------------------------------------------

def majority(bits):
    """Majority vote of an odd number of classical bits as a Qiskit classical expression.

    It is the OR over all subsets of size (R+1)/2 of the AND of the bits in the
    subset; e.g. for R = 3: (a AND b) OR (a AND c) OR (b AND c).
    For R = 1 it is just the bit itself.
    """
    if len(bits) % 2 == 0:
        raise ValueError("majority vote needs an odd number of bits")
    need = len(bits) // 2 + 1
    result = None
    for subset in itertools.combinations(bits, need):
        term = expr.lift(subset[0])
        for b in subset[1:]:
            term = expr.logic_and(term, b)
        result = term if result is None else expr.logic_or(result, term)
    return result


def apply_correction(qc, data, s):
    """Active correction: 12 classically conditioned gates from the lookup table.

    s = 8 syndrome values (Clbits or Bool expressions such as a majority vote),
    in the order of code.STABILIZERS. Same table as code.lookup_correction.
    """
    AND, NOT = expr.logic_and, expr.logic_not
    # Bit-flip (X) corrections, one block at a time, from its two Z-checks.
    for b, (q0, q1, q2) in enumerate(BLOCKS):
        s1, s2 = s[2 * b], s[2 * b + 1]
        with qc.if_test(AND(s1, NOT(s2))):
            qc.x(data[q0])
        with qc.if_test(AND(s1, s2)):
            qc.x(data[q1])
        with qc.if_test(AND(NOT(s1), s2)):
            qc.x(data[q2])
    # Phase-flip (Z) corrections from the two X-checks (any qubit of the block works).
    t1, t2 = s[6], s[7]
    with qc.if_test(AND(t1, NOT(t2))):
        qc.z(data[0])
    with qc.if_test(AND(t1, t2)):
        qc.z(data[3])
    with qc.if_test(AND(NOT(t1), t2)):
        qc.z(data[6])


def correct_from_rounds(qc, data, registers):
    """Majority-vote each syndrome bit over the given round registers, then correct."""
    votes = [majority([reg[i] for reg in registers]) for i in range(8)]
    apply_correction(qc, data, votes)


# ----------------------------------------------------------------------------
# Full pipelines
# ----------------------------------------------------------------------------

def single_state_circuit(label, errors=None, rounds=1):
    """Deterministic test pipeline for one input state.

    prepare `label` on d0 -> encode -> inject `errors` (list of (kind, qubit))
    -> `rounds` syndrome rounds -> majority + correction -> decode
    -> rotate d0 to the Z basis -> measure d0 into "out" and d1..d8 into "rest".
    Success: "out" equals the eigenvalue bit of the input and "rest" is all 0.
    """
    if rounds < 1 or rounds % 2 == 0:
        raise ValueError("rounds must be odd and >= 1")   # the majority vote needs an odd number
    d = QuantumRegister(9, "d")
    a = QuantumRegister(8, "a")
    syn = [ClassicalRegister(8, f"syn{r}") for r in range(rounds)]
    out = ClassicalRegister(1, "out")
    rest = ClassicalRegister(8, "rest")
    qc = QuantumCircuit(d, a, *syn, out, rest)

    prepare_input(qc, d[0], label)
    qc.compose(encoder(), qubits=d, inplace=True)
    qc.barrier(label="error")
    for kind, qubit in errors or []:
        if not 0 <= qubit < 9:   # a negative index would silently hit d8, d7, ...
            raise ValueError(f"error qubit {qubit} must be in 0..8")
        apply_pauli(qc, d[qubit], kind)
    qc.barrier(label="syndrome")
    for reg in syn:
        syndrome_round(qc, d, a, reg)
    qc.barrier(label="correct")
    correct_from_rounds(qc, d, syn)
    qc.barrier(label="decode")
    qc.compose(decoder(), qubits=d, inplace=True)
    rotate_to_z_basis(qc, d[0], label)
    qc.measure(d[0], out[0])
    qc.measure(d[1:], rest)
    return qc


def memory_circuit(px, py, pz, meas_flip=0.0, rounds=1, final_ideal_round=True,
                   encoded=True, fault=None, fault_round=0, data_errors=None):
    """Monte-Carlo pipeline with a Bell-pair (reference qubit) logical readout.

    H(ref), CX(ref, d0) entangles a reference qubit with the logical qubit.
    Encoded: encode -> Pauli channel on each data qubit (once) -> `rounds`
    noisy syndrome rounds -> majority vote + correction -> optional final
    ideal round + correction -> decode. Unencoded: Pauli channel on d0 only.
    Then CX(ref, d0), H(ref) and measuring (ref, d0) into "bell" tells which
    logical Pauli was left: (0,0) I, (0,1) X_L, (1,0) Z_L, (1,1) Y_L.
    fault = (check_index, k, pauli): explicit ancilla fault in round `fault_round`.
    data_errors = list of (kind, qubit): deterministic data errors added after the channel.
    With encoded=False there are no syndrome rounds, so meas_flip, rounds and fault are ignored.
    """
    if rounds < 1 or rounds % 2 == 0:
        raise ValueError("rounds must be odd and >= 1")   # the majority vote needs an odd number
    # 'not all(0 <= x <= 1)' also rejects NaN (every comparison with NaN is False)
    # The 1e-12 tolerance (same rule as noise.pauli_channel) accepts sums such as
    # 0.33 + 0.56 + 0.11 = 1.0000000000000002 that are 1 up to floating-point rounding.
    if not all(0 <= x <= 1 for x in (px, py, pz, meas_flip)) or px + py + pz > 1 + 1e-12:
        raise ValueError(f"invalid probabilities px, py, pz, meas_flip = {(px, py, pz, meas_flip)}")
    if fault is not None and fault_round not in range(rounds):   # also rejects e.g. 0.5
        raise ValueError(f"fault_round {fault_round} must be in 0..rounds-1 = 0..{rounds - 1}")
    ref = QuantumRegister(1, "ref")
    d = QuantumRegister(9 if encoded else 1, "d")
    bell = ClassicalRegister(2, "bell")
    if not encoded:
        qc = QuantumCircuit(ref, d, bell)
    else:
        a = QuantumRegister(8, "a")
        syn = [ClassicalRegister(8, f"syn{r}") for r in range(rounds)]
        synf = ClassicalRegister(8, "synf")
        regs = syn + ([synf] if final_ideal_round else [])
        qc = QuantumCircuit(ref, d, a, bell, *regs)

    qc.h(ref[0])
    qc.cx(ref[0], d[0])
    if encoded:
        qc.compose(encoder(), qubits=d, inplace=True)
    qc.barrier(label="noise")
    if px + py + pz > 0:
        for q in d:
            qc.append(pauli_channel(px, py, pz), [q])
    for kind, qubit in data_errors or []:
        if not 0 <= qubit < len(d):   # a negative index would silently hit d8, d7, ...
            raise ValueError(f"data error qubit {qubit} must be in 0..{len(d) - 1}")
        apply_pauli(qc, d[qubit], kind)

    if encoded:
        qc.barrier(label="syndrome")
        for r, reg in enumerate(syn):
            syndrome_round(qc, d, a, reg, meas_flip, fault if r == fault_round else None)
        qc.barrier(label="correct")
        correct_from_rounds(qc, d, syn)
        if final_ideal_round:
            qc.barrier(label="final round")
            syndrome_round(qc, d, a, synf)
            apply_correction(qc, d, list(synf))
        qc.barrier(label="decode")
        qc.compose(decoder(), qubits=d, inplace=True)

    qc.cx(ref[0], d[0])
    qc.h(ref[0])
    qc.measure(ref[0], bell[0])
    qc.measure(d[0], bell[1])
    return qc
