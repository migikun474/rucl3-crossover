"""Numbers added in the revision (reviewer requests), from the committed data.

    python scripts/revision_numbers.py

* crossover at physical error rates 1e-3, 5e-4 (today's best trapped-ion and
  superconducting gates) and 1e-4, for nanosecond and microsecond gates;
* logical qubits and T gates per shot at N*, to compare with vendor roadmaps;
* scenarios with parallel hardware on both sides;
* first- against second-order Trotter (steps and rotations per shot).

Writes paper/revision_numbers.tex (macros) and paper/table1.tex.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rucl3  # noqa: E402,F401
import numpy as np  # noqa: E402
from rucl3.analysis.crossover import _terms, crossover  # noqa: E402
from rucl3.analysis.fits import fit_classical, fit_trotter, read_jsonl  # noqa: E402
from rucl3.model import params as P  # noqa: E402
from rucl3.quantum.resources import quantum_cost, step_profile  # noqa: E402
from rucl3.target import DEFAULT  # noqa: E402

DATA = ROOT / "data"
YEAR = 3.156e7
LABEL = {"winter2017": "Winter", "ran2017": "Ran", "laurell2020": "Laurell"}
ERR_KEYS = ["oneQubitMeasurementErrorRate", "oneQubitGateErrorRate", "twoQubitGateErrorRate",
            "tGateErrorRate", "idleErrorRate"]


def model(base, p):
    """A predefined estimator qubit model with all error rates set to p."""
    d = {"name": base}
    d.update({k: p for k in ERR_KEYS})
    return d


HARDWARE = {  # label: (estimator model, short tag for macros)
    "ns, $10^{-3}$": (1e-3, "NsA"),
    "ns, $5{\\times}10^{-4}$": (model("qubit_gate_ns_e3", 5e-4), "NsM"),
    "ns, $10^{-4}$": (1e-4, "NsB"),
    "$\\mu$s, $5{\\times}10^{-4}$": (model("qubit_gate_us_e3", 5e-4), "UsM"),
}


def human_time(s):
    for unit, v in [("yr", YEAR), ("d", 86400), ("h", 3600), ("min", 60)]:
        if s >= v:
            x = s / v
            return (f"{x:.2g}" if x < 100 else f"{x:.3g}") + f"~{unit}"
    return f"{s:.2g}~s"


def first_below(N, q, c):
    idx = np.nonzero(q < c)[0]
    return int(N[idx[0]]) if len(idx) else None


def main():
    target = DEFAULT
    macros, rows = {}, []
    Ns = range(16, 121, 2)
    for pname in LABEL:
        p = P.get(pname)
        stored = json.loads((DATA / f"crossover_{pname}.json").read_text())
        S_peak = stored["S_peak"]  # inelastic reference peak, computed from the exact spectra
        cfit = fit_classical([r for r in read_jsonl(DATA / "exact_runs.jsonl")
                              if r["params"] == pname])
        scan = [r for r in read_jsonl(DATA / "trotter_scan.jsonl") if r["params"] == pname]
        spec = fit_trotter(scan, 2, conservative=True).spec
        hw_list = HARDWARE.items() if pname == "winter2017" else [("ns, $10^{-4}$", (1e-4, "NsB"))]
        for hw, (qm, tag) in hw_list:
            res = crossover(p, target, spec, cfit, S_peak, Ns, qm)
            Ns_star = res.N_star
            i = list(res.N).index(Ns_star)
            qc = quantum_cost(Ns_star, list(_terms(p, Ns_star)), target, spec, S_peak, qm)
            last = qc.per_shot[-1]
            rows.append({"set": LABEL[pname], "hw": hw, "N": Ns_star,
                         "logical": last["logical_qubits"], "tstates": last["t_states"],
                         "d": last["code_distance"], "phys": qc.physical_qubits,
                         "shot_s": last["runtime_s"], "total": res.quantum_s[i],
                         "classical": res.classical_s[i]})
            L = LABEL[pname]
            macros[f"rev{L}{tag}Nstar"] = str(Ns_star)
            macros[f"rev{L}{tag}Logical"] = str(last["logical_qubits"])
            macros[f"rev{L}{tag}Tstates"] = f"{last['t_states'] / 1e6:.1f}"
            macros[f"rev{L}{tag}PhysQ"] = f"{qc.physical_qubits / 1e6:.2g}"
            macros[f"rev{L}{tag}Runtime"] = human_time(res.quantum_s[i])
            macros[f"rev{L}{tag}Shots"] = f"{qc.shots:.2g}"
            macros[f"rev{L}{tag}Circuits"] = f"{qc.circuits:.2g}"
            if pname == "winter2017" and tag == "NsB":
                # parallel hardware: P_q quantum computers, classical machine P_c faster
                for (pq, pc, word) in [(1e3, 1e3, "Equal"), (1e2, 1e4, "ClassicalAhead"),
                                       (1e4, 1e4, "EqualBig")]:
                    nst = first_below(res.N, res.quantum_s / pq, res.classical_s / pc)
                    j = list(res.N).index(nst)
                    macros[f"par{word}Nstar"] = str(nst)
                    macros[f"par{word}Q"] = human_time(res.quantum_s[j] / pq)
                    macros[f"par{word}C"] = human_time(res.classical_s[j] / pc)
                execs = qc.shots * qc.circuits
                macros["revExecutions"] = f"{execs:.1g}".replace("e+0", "\\times10^{").replace(
                    "e+", "\\times10^{") + "}"

    # first- vs second-order Trotter at the baseline target
    scan = [r for r in read_jsonl(DATA / "trotter_scan.jsonl") if r["params"] == "winter2017"]
    terms = list(_terms(P.get("winter2017"), 38))
    eps_trot = 0.5 * target.eps
    for order, word in [(1, "One"), (2, "Two")]:
        try:
            tf = fit_trotter(scan, order, conservative=True)
        except ValueError:
            continue
        rot, _ = step_profile(terms, order)
        r = tf.spec.steps(38, target.T, target.T, eps_trot)
        macros[f"trot{word}A"] = f"{tf.spec.A:.2g}"
        macros[f"trot{word}P"] = f"{tf.spec.p:.2f}"
        macros[f"trot{word}N"] = str(tf.n_points)
        macros[f"trot{word}Steps"] = str(r)
        macros[f"trot{word}Rot"] = f"{rot * r:.2g}".replace("e+0", "\\times10^{").replace(
            "e+", "\\times10^{") + ("}" if "e" in f"{rot * r:.2g}" else "")
    if "trotOneSteps" in macros:
        macros["trotRatio"] = f"{int(macros['trotOneSteps']) / int(macros['trotTwoSteps']):.0f}"

    (DATA / "revision.json").write_text(json.dumps(rows, indent=1, default=float))
    bad = [k for k in macros if not k.isalpha()]
    if bad:
        raise ValueError(f"macro names must be letters only: {bad}")
    with open(ROOT / "paper" / "revision_numbers.tex", "w") as f:
        f.write("% generated by scripts/revision_numbers.py -- do not edit by hand\n")
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    with open(ROOT / "paper" / "table1.tex", "w") as f:
        f.write("% generated by scripts/revision_numbers.py -- do not edit by hand\n")
        f.write("\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n")
        f.write("Set & Gates, $p$ & $N^*$ & Logical & T states & $d$ & Phys. & Runtime \\\\\n")
        f.write(" & & & qubits & per shot & & qubits & at $N^*$ \\\\\n\\midrule\n")
        for r in rows:
            f.write(f"{r['set']} & {r['hw']} & {r['N']} & {r['logical']} & "
                    f"${r['tstates'] / 1e6:.1f}$\\,M & {r['d']} & "
                    f"${r['phys'] / 1e6:.2g}$\\,M & {human_time(r['total'])} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    for k, v in macros.items():
        print(k, v)


if __name__ == "__main__":
    main()
