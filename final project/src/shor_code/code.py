"""Static description of the [[9,1,3]] Shor code: qubit layout, stabilizers,
logical operators and the lookup-table decoder.

Everything here is plain data or Pauli algebra with qiskit.quantum_info.Pauli.
No circuits and no simulation, so it can serve as an independent reference
for the circuit code in circuits.py.

Qubit layout: data qubits d0..d8 in three blocks B0=(0,1,2), B1=(3,4,5), B2=(6,7,8).
Qiskit is little-endian: in a Pauli label the RIGHTMOST character is qubit 0.
Always build Paulis with pauli_on() to avoid label mistakes.
"""

from qiskit.quantum_info import Pauli

N_DATA = 9

# The three blocks of the inner bit-flip (repetition) code.
BLOCKS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]

# Z-type checks (detect X errors): neighbouring pairs inside each block.
Z_CHECKS = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8)]

# X-type checks (detect Z errors): compare the phase of neighbouring blocks.
X_CHECKS = [(0, 1, 2, 3, 4, 5), (3, 4, 5, 6, 7, 8)]


def pauli_on(kind, qubits, n=N_DATA):
    """Return the Pauli with `kind` ('X', 'Y' or 'Z') on `qubits` and I elsewhere.

    Handles Qiskit's little-endian labels: qubit q is character n-1-q.
    """
    label = ["I"] * n
    for q in qubits:
        label[n - 1 - q] = kind
    return Pauli("".join(label))


# The 8 stabilizer generators: 6 Z-type first, then 2 X-type.
# This is also the order of the 8 syndrome bits s[0..7].
STABILIZERS = [pauli_on("Z", c) for c in Z_CHECKS] + [pauli_on("X", c) for c in X_CHECKS]

# Logical operators. Note the "swap" relative to the physical names:
# X_L is made of Z's (it flips the sign between |000>+|111> and |000>-|111>
# in every block, i.e. maps |0_L> <-> |1_L>), and Z_L is made of X's.
LOGICAL_X = pauli_on("Z", [0, 3, 6])   # equivalent to Z^{(x)9} up to stabilizers
LOGICAL_Z = pauli_on("X", [0, 1, 2])   # equivalent to X^{(x)9} up to stabilizers

# Six single-qubit input states (same labels and preparation gates as Lecture 3.3).
# label -> (gates applied to |0>, Pauli it is an eigenstate of, eigenvalue)
INPUT_STATES = {
    "0": ([], "Z", +1),
    "1": (["x"], "Z", -1),
    "+": (["h"], "X", +1),
    "-": (["h", "z"], "X", -1),
    "+i": (["h", "s"], "Y", +1),
    "-i": (["h", "sdg"], "Y", -1),
}


def pauli_to_str(pauli):
    """Readable label with explicit qubit indices, e.g. 'X2 X3 X4 X5' (or 'I'). Phase is ignored."""
    terms = []
    for q in range(pauli.num_qubits):
        x, z = bool(pauli.x[q]), bool(pauli.z[q])
        if x or z:
            terms.append({(True, False): "X", (False, True): "Z", (True, True): "Y"}[(x, z)] + str(q))
    return " ".join(terms) if terms else "I"


def single_qubit_error(kind, qubit):
    """Pauli error `kind` on a single data qubit, as a 9-qubit Pauli."""
    return pauli_on(kind, [qubit])


def expected_syndrome(error):
    """Predicted 8 syndrome bits: bit i is 1 iff the error anticommutes with stabilizer i."""
    return [int(error.anticommutes(s)) for s in STABILIZERS]


def lookup_correction(syndrome):
    """Lookup-table decoder: map 8 syndrome bits to a correction Pauli.

    Z-check bits of block b, (s1, s2) = (s[2b], s[2b+1]):
        (1,0) -> X on the first qubit, (1,1) -> X on the middle qubit,
        (0,1) -> X on the last qubit,  (0,0) -> nothing.
    X-check bits (t1, t2) = (s[6], s[7]):
        (1,0) -> Z on d0 (block B0), (1,1) -> Z on d3 (B1), (0,1) -> Z on d6 (B2).
    Any qubit of a block would do for the Z correction, because Z_i Z_j inside
    a block is a stabilizer (the code is degenerate).
    """
    correction = pauli_on("I", [])
    for b, (q0, q1, q2) in enumerate(BLOCKS):
        s1, s2 = syndrome[2 * b], syndrome[2 * b + 1]
        if s1 and not s2:
            correction = correction.compose(pauli_on("X", [q0]))
        elif s1 and s2:
            correction = correction.compose(pauli_on("X", [q1]))
        elif s2 and not s1:
            correction = correction.compose(pauli_on("X", [q2]))
    t1, t2 = syndrome[6], syndrome[7]
    if t1 and not t2:
        correction = correction.compose(pauli_on("Z", [0]))
    elif t1 and t2:
        correction = correction.compose(pauli_on("Z", [3]))
    elif t2 and not t1:
        correction = correction.compose(pauli_on("Z", [6]))
    return correction


def logical_class(residual):
    """Which logical Pauli ('I', 'X', 'Y', 'Z') a residual error acts as.

    The residual (error times correction) must commute with every stabilizer,
    i.e. it is back in the code space. Then it is a logical X component iff it
    anticommutes with LOGICAL_Z, and a logical Z component iff it anticommutes
    with LOGICAL_X.
    """
    if not all(residual.commutes(s) for s in STABILIZERS):
        raise ValueError("residual is not in the code space")
    has_x = residual.anticommutes(LOGICAL_Z)
    has_z = residual.anticommutes(LOGICAL_X)
    return {(False, False): "I", (True, False): "X", (False, True): "Z", (True, True): "Y"}[(has_x, has_z)]
