"""Run all experiments of the project and save data (CSV) and figures (PNG + PDF).

Usage (from the project directory):
    .venv/Scripts/python scripts/run_experiments.py            # full run (~8 min)
    .venv/Scripts/python scripts/run_experiments.py --quick    # small grids (< 1 min)
    .venv/Scripts/python scripts/run_experiments.py --only E1,E5 --seed 2026

Full results go to data/ and figures/; --quick writes to data/quick/ and
figures/quick/, and a seed other than 2026 writes to data/seed<N>/ and
figures/seed<N>/, so neither ever overwrites the committed full results.

E1 code capacity (perfect syndrome) for 4 Pauli channels + unencoded baseline
E2 syndrome measurement errors, 1 round vs majority vote over 3 / 5 rounds
E3 six input states x every single-qubit X, Y, Z error (deterministic)
E4 syndrome table of all 27 single-qubit errors (Aer vs anticommutation)
E5 ancilla faults (hook errors) and their propagation to the data
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from shor_code import theory
from shor_code.circuits import apply_correction, encoder, memory_circuit, single_state_circuit, syndrome_round
from shor_code.code import (INPUT_STATES, expected_syndrome, lookup_correction, pauli_to_str,
                            single_qubit_error)
from shor_code.noise import CHANNELS
from shor_code.plotting import (plot_class_breakdown, plot_code_capacity, plot_hook_table,
                                plot_measurement_vs_p, plot_measurement_vs_q, plot_six_state_grid,
                                plot_syndrome_heatmap)
from shor_code.propagation import x_check_fault_table, z_check_fault_table
from shor_code.simulate import logical_error_rate, run_single_outcome, standard_error, syndrome_list

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED = 2026   # master seed of the committed results in data/ and figures/

# Parameter grids: (full, quick).
E1_P = ([0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.13, 0.16, 0.20], [0.02, 0.05, 0.1, 0.2])
E1_SHOTS = (20_000, 2_000)
E2A_P = ([0.01, 0.02, 0.03, 0.05, 0.07, 0.10], [0.02, 0.05])
E2B_P = 0.03
E2B_Q = ([0.0, 0.01, 0.02, 0.05, 0.1, 0.2], [0.0, 0.05, 0.2])
E2_SHOTS = (10_000, 1_000)
E2C_SHOTS = (5_000, 1_000)
ROUNDS = [1, 3, 5]


def write_csv(path, rows):
    """Write a list of dicts to a CSV file (columns = keys of the first row)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path.relative_to(ROOT)} ({len(rows)} rows)", flush=True)


def save_figure(fig, path):
    """Save a matplotlib figure as PNG (dpi 200) and PDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})   # no date: same bytes every run
    print(f"  wrote {path.relative_to(ROOT)}.png/.pdf", flush=True)


def mc_row(experiment, channel, p, probs, shots, seed, q=0.0, rounds=1, encoded=True,
           final_ideal_round=True):
    """Run one Monte-Carlo point and return it as a CSV row."""
    px, py, pz = probs
    rate, shots, failures, by_type = logical_error_rate(
        px, py, pz, shots, seed, meas_flip=q, rounds=rounds, encoded=encoded,
        final_ideal_round=final_ideal_round)
    return {"experiment": experiment, "channel": channel, "encoded": int(encoded), "p": p,
            "px": px, "py": py, "pz": pz, "q": q, "rounds": rounds,
            "final_ideal_round": int(final_ideal_round), "shots": shots, "failures": failures,
            "p_L": rate, "se": standard_error(rate, shots), "n_X": by_type["X"],
            "n_Y": by_type["Y"], "n_Z": by_type["Z"], "seed": seed}


def point_seed(master, experiment, index):
    """A well-separated simulator seed for one data point.

    Aer seeds shot i with (seed_simulator + i), so the points must NOT use
    consecutive seeds (seed s+1 would replay the shots of seed s shifted by one).
    We therefore hash (master, experiment, index) into a random 62-bit seed;
    two points then (almost surely) never share any shot seeds.
    """
    return int(np.random.default_rng([master, experiment, index]).integers(2**62))


def crossing(p, p_l):
    """Where a measured p_L(p) curve crosses p_L = p (linear interpolation in log-log)."""
    r = np.log(np.maximum(p_l, 1e-12)) - np.log(p)
    for i in range(len(p) - 1):
        if r[i] < 0 <= r[i + 1]:
            t = -r[i] / (r[i + 1] - r[i])
            return float(np.exp(np.log(p[i]) + t * (np.log(p[i + 1]) - np.log(p[i]))))
    return float("nan")


def fit_slope(channel, encoded, rows):
    """Fit log p_L = slope * log p + c to MC points, with the standard error of the slope.

    Each point is weighted by 1/sigma of log p_L, i.e. p_L / SE, so that points
    with few failures (large relative error) count less. cov="unscaled" takes the
    slope's uncertainty from these error bars alone (slope_se = sqrt(cov[0, 0])).
    slope_exact: the same weighted fit applied to the exact values at the same p,
    so it is directly comparable with the MC slope.
    slope_exact_local: d log p_L / d log p of the exact curve at p = 0.01
    (central difference); it tends to 2 only as p -> 0.
    """
    log_p = np.log([r["p"] for r in rows])
    log_pl = np.log([r["p_L"] for r in rows])
    weights = [r["p_L"] / r["se"] for r in rows]
    (slope, intercept), cov = np.polyfit(log_p, log_pl, 1, w=weights, cov="unscaled")
    exact_slope = np.polyfit(log_p, np.log([r["exact"] for r in rows]), 1, w=weights)[0]

    def exact(p):
        """Exact p_L of this channel at p (the unencoded qubit fails with probability p)."""
        return theory.exact_logical_error_rate(*CHANNELS[channel](p)) if encoded else p

    h = 1.01
    local = (math.log(exact(0.01 * h)) - math.log(exact(0.01 / h))) / (2 * math.log(h))
    return {"channel": channel, "encoded": encoded, "slope": slope, "slope_se": math.sqrt(cov[0, 0]),
            "slope_exact": exact_slope, "slope_exact_local_p0.01": local,
            "prefactor": math.exp(intercept), "points": len(rows), "fit_range": "p <= 0.05"}


# ----------------------------------------------------------------------------
# E1: code capacity
# ----------------------------------------------------------------------------

def run_e1(quick, seed, data, figs):
    """Logical error rate vs p for 4 channels, perfect syndrome, plus unencoded baseline."""
    p_grid, shots = E1_P[quick], E1_SHOTS[quick]
    rows, index = [], 0
    for channel, to_probs in CHANNELS.items():
        for encoded in (True, False):
            for p in p_grid:
                index += 1
                # With perfect syndromes one round already returns the state to the
                # code space, so the final ideal round would never change anything.
                row = mc_row("E1", channel, p, to_probs(p), shots,
                             point_seed(seed, 1, index), encoded=encoded,
                             final_ideal_round=False)
                exact = theory.exact_logical_probs(*to_probs(p))
                row["exact"] = 1 - exact["I"] if encoded else p
                row["leading_order"] = theory.leading_order_rate(*to_probs(p)) if encoded else p
                row.update({f"exact_{k}": exact[k] if encoded else "" for k in "XYZ"})
                rows.append(row)
        print(f"  E1 {channel} done", flush=True)
    write_csv(data / "code_capacity.csv", rows)

    fits, thresholds = [], []
    for channel in CHANNELS:
        for encoded in (1, 0):
            mine = [r for r in rows if r["channel"] == channel and r["encoded"] == encoded
                    and r["p"] <= 0.05 and r["failures"] > 0]
            if len(mine) >= 2:
                fits.append(fit_slope(channel, encoded, mine))
        enc = [r for r in rows if r["channel"] == channel and r["encoded"] == 1]
        thresholds.append({"channel": channel, "theory": theory.pseudo_threshold(channel),
                           "monte_carlo": crossing(np.array([r["p"] for r in enc]),
                                                   np.array([r["p_L"] for r in enc])),
                           "leading_coefficient": theory.leading_order_rate(*CHANNELS[channel](1.0))})
    write_csv(data / "fits.csv", fits)
    write_csv(data / "pseudo_thresholds.csv", thresholds)

    th = {t["channel"]: t["theory"] for t in thresholds}
    save_figure(plot_code_capacity(rows, th), figs / "F7_code_capacity")
    save_figure(plot_class_breakdown(rows), figs / "F8_logical_class_breakdown")


# ----------------------------------------------------------------------------
# E2: measurement errors and majority vote
# ----------------------------------------------------------------------------

def run_e2(quick, seed, data, figs):
    """Noisy syndrome bits (flip prob q), 1 round vs majority vote over 3 / 5 rounds."""
    shots = E2_SHOTS[quick]
    rows, index = [], 0
    for p in E2A_P[quick]:                          # E2a: q = p
        for R in ROUNDS:
            index += 1
            rows.append(mc_row("E2a", "depolarizing", p, CHANNELS["depolarizing"](p), shots,
                               point_seed(seed, 2, index), q=p, rounds=R))
    print("  E2a done", flush=True)
    p = E2B_P
    for q in E2B_Q[quick]:                          # E2b: fixed p, vary q
        for R in ROUNDS:
            index += 1
            rows.append(mc_row("E2b", "depolarizing", p, CHANNELS["depolarizing"](p), shots,
                               point_seed(seed, 2, index), q=q, rounds=R))
    print("  E2b done", flush=True)
    for final in (True, False):                     # E2c: measurement errors only
        index += 1
        rows.append(mc_row("E2c", "none", 0.0, (0.0, 0.0, 0.0), E2C_SHOTS[quick],
                           point_seed(seed, 2, index), q=0.2, rounds=1, final_ideal_round=final))
    for r in rows:
        # Both theory columns assume the final ideal round, so they are left empty without it.
        with_final = r["final_ideal_round"] == 1
        r["leading_order"] = (theory.leading_order_with_meas(r["p"], r["q"], r["rounds"])
                              if with_final else "")
        r["exact"] = float(theory.exact_with_meas(r["p"], r["q"], r["rounds"])) if with_final else ""
        r["q_R"] = theory.majority_flip_prob(r["q"], r["rounds"])
    write_csv(data / "measurement_errors.csv", rows)
    save_figure(plot_measurement_vs_p([r for r in rows if r["experiment"] == "E2a"]),
                figs / "F10_measurement_errors_vs_p")
    save_figure(plot_measurement_vs_q([r for r in rows if r["experiment"] == "E2b"], E2B_P),
                figs / "F11_measurement_errors_vs_q")


# ----------------------------------------------------------------------------
# E3 / E4: deterministic single-error experiments
# ----------------------------------------------------------------------------

def run_e3(quick, seed, data, figs):
    """Six input states x (no error + X, Y, Z on every qubit): full Qiskit pipeline."""
    rows = []
    cases = [("none", "")] + [(kind, q) for kind in "XYZ" for q in range(9)]
    for label, (_, _, eigenvalue) in INPUT_STATES.items():
        expected_out = 0 if eigenvalue == +1 else 1
        for kind, q in cases:
            errors = [] if kind == "none" else [(kind, q)]
            qc = single_state_circuit(label, errors)
            regs = run_single_outcome(qc, shots=10, seed=point_seed(seed, 3, 0))
            syndrome = syndrome_list(regs["syn0"])
            out_ok = int(regs["out"]) == expected_out
            rest_ok = regs["rest"] == "0" * 8
            rows.append({"label": label, "error": kind, "qubit": q,
                         "syndrome": "".join(map(str, syndrome)),
                         "correction": pauli_to_str(lookup_correction(syndrome)),
                         "d0_correct": int(out_ok), "rest_clean": int(rest_ok),
                         "passed": int(out_ok and rest_ok)})
    write_csv(data / "six_states_single_errors.csv", rows)
    print(f"  E3: {sum(r['passed'] for r in rows)}/{len(rows)} passed", flush=True)
    save_figure(plot_six_state_grid(rows), figs / "F9_six_states_pass_grid")


def run_e4(quick, seed, data, figs):
    """Measured syndrome of every single-qubit Pauli error vs the anticommutation prediction."""
    rows = []
    for kind in "XYZ":
        for q in range(9):
            qc = single_state_circuit("0", [(kind, q)])
            regs = run_single_outcome(qc, seed=point_seed(seed, 4, 0))
            measured = "".join(map(str, syndrome_list(regs["syn0"])))
            predicted = "".join(map(str, expected_syndrome(single_qubit_error(kind, q))))
            rows.append({"error": kind, "qubit": q, "syndrome_aer": measured,
                         "syndrome_predicted": predicted, "match": int(measured == predicted)})
    write_csv(data / "syndrome_table.csv", rows)
    save_figure(plot_syndrome_heatmap(rows), figs / "F6_syndrome_table")


# ----------------------------------------------------------------------------
# E5: hook errors
# ----------------------------------------------------------------------------

def run_e5(quick, seed, data, figs):
    """Ancilla faults on an X-check (hook errors) and on a Z-check, verified in Aer."""
    x_rows = x_check_fault_table(check=0, pauli="X")
    rows = x_rows + x_check_fault_table(check=0, pauli="Z") + z_check_fault_table(check=0)
    write_csv(data / "hook_errors.csv", rows)
    bad = sum(r["logical_aer"] != "I" for r in x_rows)
    print(f"  E5: {bad} of {len(x_rows)} X-fault positions give a logical error", flush=True)
    save_figure(plot_hook_table(x_rows), figs / "F12_hook_errors")


# ----------------------------------------------------------------------------
# Circuit statistics (gate counts for the report)
# ----------------------------------------------------------------------------

def circuit_stats(data):
    """Gate counts of the main building blocks -> data/circuit_stats.csv."""
    d, a, s = QuantumRegister(9, "d"), QuantumRegister(8, "a"), ClassicalRegister(8, "s")
    one_round = QuantumCircuit(d, a, s)
    syndrome_round(one_round, d, a, s)
    correction = QuantumCircuit(d, s)
    apply_correction(correction, d, list(s))
    circuits = {"encoder": encoder(), "syndrome_round": one_round, "correction": correction,
                "memory_R1": memory_circuit(0.01, 0.01, 0.01, rounds=1),
                "memory_R3": memory_circuit(0.01, 0.01, 0.01, meas_flip=0.01, rounds=3)}
    rows = []
    for name, qc in circuits.items():
        ops = qc.count_ops()
        rows.append({"circuit": name, "qubits": qc.num_qubits, "clbits": qc.num_clbits,
                     **{g: ops.get(g, 0) for g in ["cx", "h", "measure", "reset", "if_else"]}})
    write_csv(data / "circuit_stats.csv", rows)


EXPERIMENTS = {"E1": run_e1, "E2": run_e2, "E3": run_e3, "E4": run_e4, "E5": run_e5}


def main():
    """Parse the command line and run the selected experiments with timing."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small grids, few shots (< 1 min)")
    parser.add_argument("--only", default=",".join(EXPERIMENTS), help="e.g. E1,E2")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="master seed")
    args = parser.parse_args()
    if args.seed < 0:   # numpy seeds must be non-negative
        parser.error("--seed must be a non-negative integer")
    names = [n.strip() for n in args.only.split(",")]
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:   # check all names before running anything
        parser.error(f"unknown experiment(s) {unknown}; choose from {list(EXPERIMENTS)}")

    quick = int(args.quick)  # 0 = full, 1 = quick: index into the (full, quick) tuples
    data = ROOT / "data" / ("quick" if quick else "")
    figs = ROOT / "figures" / ("quick" if quick else "")
    if args.seed != DEFAULT_SEED:   # never overwrite the committed default-seed results
        data, figs = data / f"seed{args.seed}", figs / f"seed{args.seed}"
    timings = []
    for name in names:
        print(f"{name} ({'quick' if quick else 'full'}) ...", flush=True)
        start = time.time()
        EXPERIMENTS[name](quick, args.seed, data, figs)
        seconds = time.time() - start
        timings.append({"experiment": name, "mode": "quick" if quick else "full",
                        "seconds": round(seconds, 1)})
        print(f"{name} finished in {seconds:.1f} s", flush=True)
    circuit_stats(data)
    # Keep the timings of experiments that were not re-run this time (--only).
    old = data / "timings.csv"
    if old.exists():
        with open(old, newline="", encoding="utf-8") as f:
            done = {t["experiment"] for t in timings}
            timings = [t for t in csv.DictReader(f) if t["experiment"] not in done] + timings
        timings.sort(key=lambda t: t["experiment"])
    write_csv(data / "timings.csv", timings)
    print("timing summary:", ", ".join(f"{t['experiment']} {t['seconds']} s" for t in timings),
          f"| total {sum(float(t['seconds']) for t in timings):.1f} s", flush=True)


if __name__ == "__main__":
    main()
