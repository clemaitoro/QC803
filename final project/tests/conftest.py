"""Shared pytest helpers."""

import pytest
from qiskit.quantum_info import StabilizerState, Statevector

from shor_code.circuits import encoder, prepare_input
from qiskit import QuantumCircuit


def encoded_circuit(label):
    """9-qubit circuit: prepare `label` on qubit 0, then encode."""
    qc = QuantumCircuit(9)
    prepare_input(qc, 0, label)
    qc.compose(encoder(), inplace=True)
    return qc


@pytest.fixture
def logical_states():
    """Exact statevectors of |0_L> and |1_L> produced by the encoder."""
    return {label: Statevector(encoded_circuit(label)) for label in ("0", "1")}


@pytest.fixture
def stabilizer_state():
    """Factory: StabilizerState of an encoded input label."""
    return lambda label: StabilizerState(encoded_circuit(label))
