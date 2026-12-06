"""The [[9,1,3]] Shor code implemented with Qiskit (QC803 final project).

Modules:
    code         stabilizers, logical operators, Pauli helpers, lookup decoder
    circuits     Qiskit circuit builders (encoder, syndrome rounds, correction, pipelines)
    noise        Pauli channel and measurement-flip noise (qiskit-aer)
    simulate     AerSimulator wrappers and logical error rate estimation
    theory       exact and leading-order formulas for the logical error rate
    propagation  ancilla-fault (hook error) propagation analysis
    plotting     matplotlib figures in the course style
"""
