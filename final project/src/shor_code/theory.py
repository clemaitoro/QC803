"""Exact and approximate formulas for the Shor-code logical error rate.

This module only uses itertools/numpy and does NOT use any circuit code, so
it is an independent cross-check of the Monte-Carlo results.

Model (code capacity): each of the 9 data qubits independently suffers X, Y, Z
with probabilities px, py, pz; syndrome extraction is perfect; lookup decoder.
Model E2 (q_r > 0): the same data noise once, then every one of the 8 syndrome
bits is wrong with probability q_r (after the majority vote), the lookup
correction is applied, and a final ideal round + correction follows.
"""

import itertools
import math

import numpy as np

from .noise import CHANNELS

# Does a single-qubit Pauli have an X part / a Z part?  (Y = i X Z has both.)
HAS_X = {"I": 0, "X": 1, "Y": 1, "Z": 0}
HAS_Z = {"I": 0, "X": 0, "Y": 1, "Z": 1}


# Lookup table of a 3-bit repetition code: (s1, s2) -> which of the 3 bits to flip.
# Used for the bit-flip code inside a block AND for the outer phase-flip code.
REPETITION_FIX = {(0, 0): (0, 0, 0), (1, 0): (1, 0, 0), (1, 1): (0, 1, 0), (0, 1): (0, 0, 1)}

# All 4 flip patterns of the 2 syndrome bits of one repetition code.
FLIPS = list(itertools.product((0, 1), repeat=2))


def repetition_fails(bits, flips):
    """Decode a 3-bit repetition code twice; return 1 if all 3 bits end up flipped.

    bits = (b0, b1, b2): which positions carry an error.
    First correction: the 2 parity checks are read with the wrong-bit pattern flips.
    Second correction: ideal checks (the final ideal round). Afterwards the
    bits are (0,0,0) = success or (1,1,1) = logical failure.
    With flips = (0, 0) this is just "fails iff at least 2 errors".
    """
    for f in (flips, (0, 0)):
        s = (bits[0] ^ bits[1] ^ f[0], bits[1] ^ bits[2] ^ f[1])
        bits = tuple(b ^ c for b, c in zip(bits, REPETITION_FIX[s]))
    return int(bits == (1, 1, 1))


def flip_prob(flips, q_r):
    """Probability of one pattern of wrong syndrome bits, each wrong with prob. q_r."""
    return math.prod(q_r if f else 1 - q_r for f in flips)


def block_table(px, py, pz, q_r=0.0):
    """2x2 table B[u, v] for one block of 3 qubits.

    u = 1 if the block's bit-flip part fails: after the (possibly wrong)
        correction the block carries X on all 3 qubits, which is Z_L-like.
        With perfect syndromes (q_r = 0) this means >= 2 X components.
    v = parity of the number of Z components (the block's phase flip).
    q_r = probability that each of the block's 2 Z-check bits is wrong.
    Enumerating all 4^3 Pauli patterns keeps the X/Z correlation of Y errors,
    and the 4 flip patterns of the 2 Z-checks add the measurement errors.
    """
    # 'not all(0 <= x <= 1)' also rejects NaN (every comparison with NaN is False)
    # The 1e-12 tolerance (same rule as noise.pauli_channel) accepts sums such as
    # 0.33 + 0.56 + 0.11 = 1.0000000000000002 that are 1 up to floating-point rounding.
    if not all(0 <= x <= 1 for x in (px, py, pz, q_r)) or px + py + pz > 1 + 1e-12:
        raise ValueError(f"invalid probabilities {(px, py, pz, q_r)}")
    prob = {"I": max(1 - px - py - pz, 0.0), "X": px, "Y": py, "Z": pz}   # max: no -2e-16 from rounding
    table = np.zeros((2, 2))
    for pattern in itertools.product("IXYZ", repeat=3):
        p = math.prod(prob[c] for c in pattern)
        x_bits = tuple(HAS_X[c] for c in pattern)
        n_z = sum(HAS_Z[c] for c in pattern)
        for flips in FLIPS:
            table[repetition_fails(x_bits, flips), n_z % 2] += p * flip_prob(flips, q_r)
    return table


def exact_logical_probs(px, py, pz, q_r=0.0):
    """Exact probabilities {"I","X","Y","Z"} of the logical Pauli after decoding.

    Three independent blocks: Z_L happens if an ODD number of blocks has a
    bit-flip failure; X_L happens if the outer 3-bit phase-flip repetition
    code fails (with q_r = 0: a MAJORITY of blocks has a phase flip).
    q_r > 0: each syndrome bit is wrong with prob. q_r, then a final ideal
    round + correction (model E2); the 2 X-check bits get their own flips.
    """
    table = block_table(px, py, pz, q_r)
    result = {"I": 0.0, "X": 0.0, "Y": 0.0, "Z": 0.0}
    for blocks in itertools.product([(0, 0), (0, 1), (1, 0), (1, 1)], repeat=3):
        p = math.prod(table[u, v] for u, v in blocks)
        z_l = sum(u for u, v in blocks) % 2 == 1
        phases = tuple(v for u, v in blocks)
        for flips in FLIPS:
            x_l = repetition_fails(phases, flips) == 1
            result[{(False, False): "I", (True, False): "X",
                    (False, True): "Z", (True, True): "Y"}[(x_l, z_l)]] += p * flip_prob(flips, q_r)
    return result


def exact_logical_error_rate(px, py, pz, q_r=0.0):
    """Exact p_L = P(X_L) + P(Y_L) + P(Z_L) = 1 - P(I) (code capacity, or model E2 when q_r > 0).

    Summing the three failure classes avoids the rounding error of 1 - P(I) when p_L is tiny.
    """
    probs = exact_logical_probs(px, py, pz, q_r)
    return probs["X"] + probs["Y"] + probs["Z"]


def pure_x_rate(p):
    """Closed form for X-only noise: block fails with f = 3p^2 - 2p^3, odd # of failing blocks."""
    f = 3 * p**2 - 2 * p**3
    return (1 - (1 - 2 * f) ** 3) / 2


def pure_z_rate(p):
    """Closed form for Z-only noise: block phase flip b (odd # of Z), then majority of 3 blocks."""
    b = (1 - (1 - 2 * p) ** 3) / 2
    return 3 * b**2 - 2 * b**3


def leading_order_rate(px, py, pz):
    """Leading order p_L ~ 9 (px+py)^2 + 27 (pz+py)^2.

    9 = 3 blocks x 3 same-block pairs of X components;
    27 = 3 block pairs x 3 x 3 qubit pairs of Z components in different blocks.
    """
    return 9 * (px + py) ** 2 + 27 * (pz + py) ** 2


def ibm_pure_y_bound(p):
    """IBM Learning bound for i.i.d. errors: fail unless at most one qubit has an error."""
    return 1 - (1 - p) ** 9 - 9 * p * (1 - p) ** 8


def majority_flip_prob(q, rounds):
    """Probability that a majority vote over `rounds` noisy copies of one bit is wrong."""
    if not 0 <= q <= 1 or rounds < 1 or rounds % 2 == 0:
        raise ValueError(f"need 0 <= q <= 1 and an odd number of rounds, got q={q}, rounds={rounds}")
    return sum(math.comb(rounds, j) * q**j * (1 - q) ** (rounds - j)
               for j in range((rounds + 1) // 2, rounds + 1))


def exact_with_meas(p, q, rounds):
    """Exact p_L of experiment E2: depolarizing data noise p, syndrome-bit flips q, R = rounds.

    The majority vote makes each syndrome bit wrong with prob. q_R, independently.
    """
    return exact_logical_error_rate(p / 3, p / 3, p / 3, majority_flip_prob(q, rounds))


def leading_order_with_meas(p, q, rounds):
    """Depolarizing data noise p plus syndrome-bit flips q, majority over `rounds`.

    p_L ~ exact code-capacity p_L(p) + 16 p q_R: 48 of the 27 x 8 combinations
    (one single-qubit data error, one wrong syndrome bit) fail, each with prob (p/3) q_R.
    Only good for p, q << 0.05; exact_with_meas gives the exact value.
    """
    return exact_logical_error_rate(p / 3, p / 3, p / 3) + 16 * p * majority_flip_prob(q, rounds)


def pseudo_threshold(channel, lo=1e-4, hi=0.5, steps=60):
    """Break-even point p* where the encoded qubit is as bad as a bare one (p_L(p*) = p*).

    Simple bisection: below p*, p_L < p (encoding helps); above it, p_L > p.
    """
    to_probs = CHANNELS[channel]
    for _ in range(steps):
        mid = (lo + hi) / 2
        if exact_logical_error_rate(*to_probs(mid)) < mid:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
