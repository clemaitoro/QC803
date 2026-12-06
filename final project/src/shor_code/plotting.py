"""Matplotlib figures in the course style (Lecture 3.3, section 2.5).

Every function takes rows as read from / written to the CSV files (lists of
dicts) and returns a Figure; saving is done by scripts/run_experiments.py.
"""

import matplotlib

matplotlib.use("Agg")  # no window needed, only files
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import theory
from .noise import CHANNELS

UNENCODED_COLOR = "0.5"
CHANNEL_COLORS = {"depolarizing": "#285B85", "X": "#C26545", "Z": "#4E8A4E", "Y": "#8761A8"}
ROUND_COLORS = {1: "#C26545", 3: "#285B85", 5: "#4E8A4E"}
FIGSIZE = (6.5, 3.8)


def _new_axes(figsize=FIGSIZE):
    """Figure + axes with the course layout and a light grid."""
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.grid(alpha=0.2)
    return fig, ax


ERRORBAR_NOTE = r"error bars: 1$\sigma$ binomial SE"
ZERO_NOTE = "; ▽ = 3/N upper limit (0 counts)"   # added only if a figure draws such a marker
ROUNDS_NOTE = "R = number of syndrome rounds"


def _column(rows, key):
    """One CSV column as a numpy array of floats."""
    return np.array([float(r[key]) for r in rows])


def _mc_points(ax, x, rate, shots, color, label, marker="o"):
    """Monte-Carlo rates with 1-sigma binomial error bars sqrt(r(1-r)/N).

    A rate of 0 cannot be drawn on a log axis, so those points are drawn as
    an open 'v' at 3/N (the 95 % upper limit when 0 of N shots failed).
    Returns True if it drew such a 'v', so the legend explains it only then.
    """
    se = np.sqrt(rate * (1 - rate) / shots)
    ok = rate > 0
    ax.errorbar(x[ok], rate[ok], yerr=se[ok], fmt=marker, ms=4, capsize=2, color=color, label=label)
    if (~ok).any():
        ax.plot(x[~ok], 3 / shots[~ok], "v", ms=5, color=color, mfc="none")
    return bool((~ok).any())


def _errorbar_note(zero_drawn):
    """Legend title text: the error-bar note, plus the 'v' note if a 0-count marker was drawn."""
    return ERRORBAR_NOTE + (ZERO_NOTE if zero_drawn else "")


def plot_code_capacity(rows, thresholds):
    """F7: log-log p_L vs p for the four channels, MC vs exact and leading order."""
    fig, ax = _new_axes()
    p_fine = np.geomspace(5e-3, 0.25, 200)
    p_lead = p_fine[p_fine <= 0.1]   # leading order is only meant for small p
    ax.plot(p_fine, p_fine, "--", color=UNENCODED_COLOR, label="unencoded ($p_L = p$)")
    # Measured unencoded points of all 4 channels (all have p_L = p), in grey.
    bare = [r for r in rows if int(r["encoded"]) == 0]
    zero = _mc_points(ax, _column(bare, "p"), _column(bare, "p_L"), _column(bare, "shots"),
               UNENCODED_COLOR, "unencoded (MC)", marker="s")
    for channel, color in CHANNEL_COLORS.items():
        mine = [r for r in rows if r["channel"] == channel and int(r["encoded"]) == 1]
        exact = [theory.exact_logical_error_rate(*CHANNELS[channel](p)) for p in p_fine]
        lead = [theory.leading_order_rate(*CHANNELS[channel](p)) for p in p_lead]
        ax.plot(p_fine, exact, "-", color=color, lw=1.2)
        ax.plot(p_lead, lead, ":", color=color, lw=1)
        zero |= _mc_points(ax, _column(mine, "p"), _column(mine, "p_L"), _column(mine, "shots"),
                           color, f"{channel} (MC)")
        p_star = thresholds[channel]
        # zorder=5 draws the star on top of the MC points and curves.
        ax.plot([p_star], [p_star], "*", ms=11, color=color, mec="k", mew=0.5, zorder=5)
    ax.plot([], [], "*", ms=11, color="0.6", mec="k", mew=0.5,
            label="pseudo-threshold (exact, colour = channel)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(top=1)
    ax.set_xlabel("physical error rate $p$")
    ax.set_ylabel("logical error rate $p_L$")
    ax.set_title("Perfect syndrome: MC (points), exact (solid), leading order (dotted)", fontsize=9)
    ax.legend(fontsize=8, title=_errorbar_note(zero), title_fontsize=7)
    return fig


def plot_class_breakdown(rows):
    """F8: depolarizing noise, probability of each logical Pauli vs p (MC and exact)."""
    fig, ax = _new_axes()
    mine = [r for r in rows if r["channel"] == "depolarizing" and int(r["encoded"]) == 1]
    p, shots = _column(mine, "p"), _column(mine, "shots")
    p_fine = np.geomspace(min(p), max(p), 200)
    colors = {"X": "#285B85", "Y": "#8761A8", "Z": "#C26545"}
    zero = False
    for kind, color in colors.items():
        exact = [theory.exact_logical_probs(x / 3, x / 3, x / 3)[kind] for x in p_fine]
        ax.plot(p_fine, exact, "-", color=color, lw=1.2)
        rate = _column(mine, f"n_{kind}") / shots
        zero |= _mc_points(ax, p, rate, shots, color, f"$P({kind}_L)$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("depolarizing error rate $p$")
    ax.set_ylabel("probability")
    ax.set_title("Logical error type, depolarizing noise: MC (points) vs exact (lines)", fontsize=9)
    ax.legend(fontsize=8, title=_errorbar_note(zero), title_fontsize=7)
    return fig


def plot_syndrome_heatmap(rows):
    """F6: measured syndrome bits (columns) for each of the 27 single-qubit errors (rows)."""
    labels = [f"{r['error']}{r['qubit']}" for r in rows]
    grid = np.array([[int(c) for c in r["syndrome_aer"]] for r in rows])
    fig, ax = plt.subplots(figsize=(4.2, 7.5), layout="constrained")
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1.4, aspect="auto")
    ax.set_xticks(range(8), ["Z0Z1", "Z1Z2", "Z3Z4", "Z4Z5", "Z6Z7", "Z7Z8", "X0..X5", "X3..X8"],
                  rotation=60, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, str(grid[i, j]), ha="center", va="center", fontsize=6,
                    color="white" if grid[i, j] else "0.4")
    ax.set_title("Syndrome of every single-qubit error (Aer)", fontsize=9)
    return fig


def plot_six_state_grid(rows):
    """F9: pass/fail grid, 6 input states x (no error + 27 single errors)."""
    states = list(dict.fromkeys(r["label"] for r in rows))
    errors = list(dict.fromkeys(f"{r['error']}{r['qubit']}" if r["error"] != "none" else "none"
                                for r in rows))
    grid = np.zeros((len(states), len(errors)))
    for r in rows:
        e = f"{r['error']}{r['qubit']}" if r["error"] != "none" else "none"
        grid[states.index(r["label"]), errors.index(e)] = int(r["passed"])
    fig, ax = plt.subplots(figsize=(6.5, 2.4), layout="constrained")
    cmap = matplotlib.colors.ListedColormap(["#C0392B", "#4E8A4E"])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(errors)), errors, rotation=90, fontsize=7)
    ax.set_yticks(range(len(states)), [f"|{s}>" for s in states], fontsize=8)
    # White lines between the cells (minor ticks sit on the cell borders at k + 0.5).
    ax.set_xticks(np.arange(len(errors) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(states) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="w", lw=0.8)
    ax.tick_params(which="minor", length=0)
    ax.set_title(f"Encode, inject, correct, decode: {int(grid.sum())}/{grid.size} passed "
                 "(green = correct output and clean d1..d8)", fontsize=9)
    return fig


def plot_measurement_vs_p(rows):
    """F10: p_L vs p with syndrome flip probability q = p, for 1, 3, 5 rounds."""
    fig, ax = _new_axes()
    p_vals = sorted({float(r["p"]) for r in rows})
    p_fine = np.geomspace(min(p_vals), max(p_vals), 200)
    ax.plot(p_fine, p_fine, "--", color=UNENCODED_COLOR, label="unencoded ($p_L = p$)")
    exact_cc = [theory.exact_logical_error_rate(x / 3, x / 3, x / 3) for x in p_fine]
    ax.plot(p_fine, exact_cc, "-", color="k", lw=1, label="perfect syndrome (exact)")
    p_coarse = np.geomspace(min(p_vals), max(p_vals), 30)   # exact E2 model is slower: 30 points
    zero = False
    for R, color in ROUND_COLORS.items():
        mine = [r for r in rows if int(r["rounds"]) == R]
        ax.plot(p_coarse, [theory.exact_with_meas(x, x, R) for x in p_coarse], "-", color=color, lw=1.2)
        ax.plot(p_fine, [theory.leading_order_with_meas(x, x, R) for x in p_fine], ":", color=color, lw=1)
        zero |= _mc_points(ax, _column(mine, "p"), _column(mine, "p_L"), _column(mine, "shots"),
                           color, f"R = {R} (MC)")
    ax.plot([], [], ":", color="k", lw=1, label="leading order ($p,q \\ll 0.05$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("data error rate $p$ (depolarizing), syndrome flip $q = p$")
    ax.set_ylabel("logical error rate $p_L$")
    ax.set_title("Noisy syndrome + majority vote: MC (points), exact (solid), leading order (dotted)",
                 fontsize=9)
    ax.legend(fontsize=8, title=ROUNDS_NOTE + "\n" + _errorbar_note(zero), title_fontsize=7)
    return fig


def plot_measurement_vs_q(rows, p):
    """F11: p_L vs syndrome flip probability q at fixed data error rate p."""
    fig, ax = _new_axes()
    q_vals = sorted({float(r["q"]) for r in rows})
    q_fine = np.linspace(0, max(q_vals), 200)
    cc = theory.exact_logical_error_rate(p / 3, p / 3, p / 3)
    ax.axhline(cc, color="k", lw=1, label="perfect syndrome (exact)")
    ax.axhline(p, color=UNENCODED_COLOR, ls="--", label="unencoded ($p_L = p$)")
    q_coarse = np.linspace(0, max(q_vals), 30)   # exact E2 model is slower: 30 points
    zero = False
    for R, color in ROUND_COLORS.items():
        mine = [r for r in rows if int(r["rounds"]) == R]
        ax.plot(q_coarse, [theory.exact_with_meas(p, x, R) for x in q_coarse], "-", color=color, lw=1.2)
        ax.plot(q_fine, [theory.leading_order_with_meas(p, x, R) for x in q_fine], ":", color=color, lw=1)
        zero |= _mc_points(ax, _column(mine, "q"), _column(mine, "p_L"), _column(mine, "shots"),
                           color, f"R = {R} (MC)")
    ax.plot([], [], ":", color="k", lw=1, label="leading order ($p,q \\ll 0.05$)")
    ax.set_xlabel("syndrome bit flip probability $q$")
    ax.set_ylabel("logical error rate $p_L$")
    ax.set_title(f"Depolarizing data noise p = {p}: MC (points), exact (solid), leading order (dotted)",
                 fontsize=9)
    ax.legend(fontsize=8, title=ROUNDS_NOTE + "\n" + _errorbar_note(zero), title_fontsize=7)
    return fig


def plot_hook_table(rows):
    """F12: X fault on the X-check ancilla after k CNOTs -> data error weight and outcome.

    Two bars per position k: the raw weight of the data error (solid) and its
    weight up to stabilizers (hatched, dashed line at 1).
    Every error of weight <= 1 up to stabilizers is always corrected (distance 3).
    Some heavier errors are corrected too, e.g. one X per block, but not >= 2 X's in an odd number of blocks.
    """
    fig, ax = _new_axes(figsize=(6.5, 3.2))
    k = np.array([int(r["k"]) for r in rows])
    weight = [int(r["weight"]) for r in rows]
    reduced = [int(r["weight_mod_stab"]) for r in rows]
    failed = [r["logical_aer"] != "I" for r in rows]
    red, green = "#C0392B", "#4E8A4E"
    colors = [red if f else green for f in failed]
    ax.bar(k - 0.2, weight, width=0.4, color=colors)
    ax.bar(k + 0.2, reduced, width=0.4, color=colors, alpha=0.5, hatch="//")
    ax.axhline(1, color="0.4", ls="--", lw=1)
    for ki, w, wr, r in zip(k, weight, reduced, rows):
        # A bar of height 0 is invisible, so write "0" where it would be.
        if w == 0:
            ax.text(ki - 0.2, 0.05, "0", ha="center", va="bottom", fontsize=7)
        if wr == 0:
            ax.text(ki + 0.2, 0.05, "0", ha="center", va="bottom", fontsize=7)
        outcome = "I" if r["logical_aer"] == "I" else f"{r['logical_aer']}_L"   # logical Pauli
        ax.text(ki, max(w, 1) + 0.1, f"{r['data_error']}\nresult: {outcome}", ha="center",
                va="bottom", fontsize=7)
    # The bars have one colour per bar, so the legend is built from proxy handles.
    handles = [Patch(color=red, label="logical error after correction"),
               Patch(color=green, label="corrected"),
               Patch(facecolor="white", edgecolor="black", label="solid bar: raw weight"),
               Patch(facecolor="white", edgecolor="black", hatch="//",
                     label="hatched bar: weight up to stabilizers"),
               Line2D([], [], color="0.4", ls="--", lw=1, label="always correctable (weight $\\leq$ 1)")]
    ax.set_ylim(0, 8)
    ax.set_xticks(k)
    ax.set_xlabel("X fault on the ancilla of X0X1X2X3X4X5 after k CNOTs")
    ax.set_ylabel("weight of data error")
    ax.set_title("Hook errors: data error left by one ancilla fault, and the result after correction (Aer)",
                 fontsize=9)
    ax.legend(handles=handles, fontsize=7, loc="upper right")
    return fig
