"""Figures 1, 2 and 4 of the paper (Fig. 3 is fig_crossover.py).

    python figures/make_figures.py --params winter2017 --N 18

Fig. 1: pipeline from neutron resolution to crossover, with the cluster.
Fig. 2: computed S(q, omega) at the symmetry-distinct momenta of one cluster.
Fig. 4: hardware needed at N* against India's targets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# TrueType (Type 42) fonts in PDFs: IEEE PDF eXpress rejects Type 3 fonts
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rucl3  # noqa: E402,F401
import numpy as np  # noqa: E402
from rucl3.analysis.crossover import NQM_QUBITS, QPIAI_TWO_QUBIT_FIDELITY  # noqa: E402
from rucl3.model.lattice import BRAVAIS, best_cluster  # noqa: E402

# reference palette, light mode (categorical slots 1-4), ink and grid
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#f4f3f0"
BOND = {"x": C1, "y": C2, "z": C3}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False})


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{name}.{ext}", dpi=300)
    print(f"wrote figures/{name}.{{pdf,png}}")


# ----------------------------------------------------------------------
def fig1(N=24):
    cl = best_cluster(N)
    fig = plt.figure(figsize=(3.4, 2.3))
    ax = fig.add_axes([0.0, 0.0, 0.58, 1.0])
    ax.axis("off")
    steps = [
        ("Neutron resolution $\\delta E$", "window $w(t)$, time $T$, accuracy $\\varepsilon$"),
        ("Classical cost", "exact Lanczos/Krylov, measured $t(N)$"),
        ("Quantum cost", "Trotter error, error-correction estimate"),
        ("Crossover $N^*$", "+ hardware roadmaps"),
    ]
    y = 0.9
    for k, (head, sub) in enumerate(steps):
        box = FancyBboxPatch((0.04, y - 0.13), 0.92, 0.17, boxstyle="round,pad=0.01,rounding_size=0.03",
                             fc=SURF, ec=GRID, lw=0.8, transform=ax.transAxes)
        ax.add_patch(box)
        ax.text(0.08, y - 0.005, head, transform=ax.transAxes, fontsize=7.5, color=INK,
                weight="bold", va="center")
        ax.text(0.08, y - 0.075, sub, transform=ax.transAxes, fontsize=6, color=INK2, va="center")
        if k < len(steps) - 1:
            ax.annotate("", xy=(0.5, y - 0.19), xytext=(0.5, y - 0.135), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
        y -= 0.245

    ax2 = fig.add_axes([0.6, 0.08, 0.4, 0.8])
    ax2.set_aspect("equal")
    ax2.axis("off")
    L = cl.supercell
    f = cl.positions @ np.linalg.inv(L)
    f -= np.floor(f + 0.05)  # fractional coordinates in [-0.05, 0.95)
    r = f @ L
    for bd in cl.nn_bonds:
        d = r[bd.j] - r[bd.i]
        if np.linalg.norm(d) < 1.01:
            ax2.plot(*np.c_[r[bd.i], r[bd.j]], color=BOND[bd.kind], lw=1.6,
                     solid_capstyle="round", zorder=1)
        else:  # bond leaves the cell: draw half-length stubs at both ends
            best = min((d + m1 * L[0] + m2 * L[1] for m1 in (-1, 0, 1) for m2 in (-1, 0, 1)),
                       key=np.linalg.norm)
            for site, vec in ((bd.i, best), (bd.j, -best)):
                ax2.plot(*np.c_[r[site], r[site] + 0.45 * vec], color=BOND[bd.kind], lw=1.6,
                         solid_capstyle="round", zorder=1)
    ax2.scatter(r[:, 0], r[:, 1], s=9, c=[INK if s == 0 else "white" for s in cl.sublattice],
                edgecolors=INK, linewidths=0.6, zorder=2)
    o = np.array([-0.05, -0.05]) @ L
    corners = np.array([o, o + L[0], o + L[0] + L[1], o + L[1], o])
    ax2.plot(corners[:, 0], corners[:, 1], color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
    for k, lab in enumerate("xyz"):
        ax2.text(0.02 + 0.34 * k, -0.02, f"{lab} bond", color=INK, fontsize=6,
                 transform=ax2.transAxes)
        ax2.plot([0.02 + 0.34 * k, 0.02 + 0.34 * k + 0.24], [-0.05, -0.05], color=BOND[lab],
                 lw=1.6, transform=ax2.transAxes, clip_on=False)
    ax2.set_title(f"{N}-site cluster", fontsize=7.5, color=INK)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"fig1_pipeline.{ext}", dpi=300)
    print("wrote figures/fig1_pipeline.{pdf,png}")


# ----------------------------------------------------------------------
def label_q(q):
    B = 2 * np.pi * np.linalg.inv(BRAVAIS).T
    f = q @ np.linalg.inv(B)
    n = np.linalg.norm(q)
    if n < 1e-9:
        return "$\\Gamma$"
    K = 4 * np.pi / (3 * np.sqrt(3))
    M = 2 * np.pi / 3
    if abs(n - K) < 1e-6:
        return "K"
    if abs(n - M) < 1e-6:
        return "M"
    if abs(f[0] * f[1]) < 1e-9 or abs(f[0] - f[1]) < 1e-9:  # along Gamma-M
        frac = {0.5: "$\\frac{1}{2}$", 0.67: "$\\frac{2}{3}$", 0.33: "$\\frac{1}{3}$"}.get(
            round(n / M, 2), f"{n / M:.2f}")
        return f"{frac}$\\Gamma$M"
    return f"|q|={n:.2f}"


def fig2(params, N):
    d = np.load(ROOT / "data" / f"exact_{params}_N{N}.npz")
    S = np.einsum("qaaw->qw", d["Sqw"]).real
    q, w = d["q"], d["omegas"]
    groups = {}
    for k in range(len(q)):
        key = round(float(S[k].max()), 6)
        groups.setdefault(key, []).append(k)
    order = sorted(groups.values(), key=lambda ks: np.linalg.norm(q[ks[0]]))
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for col, ks in zip([C1, C2, C3, C4], order):
        k = ks[0]
        ax.plot(w, S[k], color=col, lw=1.8, label=f"{label_q(q[k])} ({len(ks)}$\\times$)")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, None)
    ax.set_xlabel("energy transfer $\\hbar\\omega$ (meV)")
    ax.set_ylabel("$S(\\mathbf{q},\\omega)$ (meV$^{-1}$)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6, loc="upper right", title=f"$N$ = {N}, multiplicity", title_fontsize=6)
    save(fig, f"fig2_spectrum_{params}_N{N}")


# ----------------------------------------------------------------------
# Announced hardware targets (company or government roadmaps, not delivered
# systems).  Physical qubits: Google milestone 6, PsiQuantum utility scale,
# IonQ 2030; logical qubits and gates: IBM Starling (2029), Blue Jay (2033+),
# Quantinuum Apollo (2029, "hundreds" of logical qubits, 1e6-1e9 gates).
ROADMAP_PHYS = [("QpiAI-Indus", 25), ("NQM 2031", 1000),
                ("Google, PsiQ.", 1e6), ("IonQ 2030", 2e6)]
ROADMAP_LOGICAL = [("IBM Starling (2029)", 200, 1e8), ("IBM Blue Jay (2033+)", 2000, 1e9)]
APOLLO = (100, 1000, 1e6, 1e9)  # logical-qubit range, gate range


def fig4(params, order=2):
    rows = json.loads((ROOT / "data" / "india.json").read_text())
    rev = json.loads((ROOT / "data" / "revision.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 2.4), gridspec_kw={"width_ratios": [1.25, 1]})
    # (a) physical qubits at N* for both surface-code layouts; bar = main set,
    # whisker = spread over the three parameter sets; roadmap targets as lines
    bars = [(1e-3, "fast", C2, 1.0), (1e-3, "min", C2, 0.5),
            (1e-4, "fast", C3, 1.0), (1e-4, "min", C3, 0.5)]
    labels = []
    for y, (perr, layout, col, alpha) in enumerate(bars):
        rs = [r for r in rows if r["p"] == perr and r["layout"] == layout and r["qubits"]]
        main = next(r for r in rs if r["params"] == params)
        qs = [r["qubits"] for r in rs]
        a.barh(y, main["qubits"], color=col, alpha=alpha, height=0.55, zorder=2)
        a.plot([min(qs), max(qs)], [y, y], color=INK, lw=0.8, zorder=3)
        for x in (min(qs), max(qs)):
            a.plot([x, x], [y - 0.12, y + 0.12], color=INK, lw=0.8, zorder=3)
        labels.append(f"$p=10^{{{int(np.log10(perr))}}}$\n{'fastest' if layout == 'fast' else 'smallest'}")
    nb = len(bars)
    for k, (name, x) in enumerate(ROADMAP_PHYS):
        a.axvline(x, color=INK2, lw=0.7, ls=(0, (2, 2)), zorder=1)
        a.text(x * (0.8 if k == 2 else 1.25), nb - 0.3, name, rotation=90,
               ha="right" if k == 2 else "left", va="bottom", fontsize=4.8, color=INK2)
    a.set_xscale("log")
    a.set_xlim(5, 1e8)
    a.set_xticks([1e1, 1e3, 1e5, 1e7])
    a.set_ylim(-0.6, nb + 2.4)
    a.set_yticks(range(nb), labels, fontsize=5.5)
    a.set_xlabel("physical qubits at $N^*$")
    a.spines[["top", "right"]].set_visible(False)
    a.set_title("(a)", fontsize=7, loc="left", color=INK)
    # (b) one shot of the crossover circuit: logical qubits and gates
    b.add_patch(plt.Rectangle((APOLLO[0], APOLLO[2]), APOLLO[1] - APOLLO[0], APOLLO[3] - APOLLO[2],
                              color=C1, alpha=0.15, lw=0, zorder=0))
    b.text(APOLLO[0] * 1.15, APOLLO[2] * 1.3, "Quantinuum\nApollo (2029)", fontsize=5,
           color=INK, va="bottom")
    for name, lq, g in ROADMAP_LOGICAL:
        b.plot(lq, g, "s", ms=4.5, color=C1, zorder=3)
        b.text(lq * 1.3 if "Starling" in name else lq, g * (1 if "Starling" in name else 1.8),
               name.replace("IBM ", "IBM\n"), fontsize=5, color=INK,
               ha="left" if "Starling" in name else "center",
               va="center" if "Starling" in name else "bottom")
    for set_name, col in [("Winter", C2), ("Ran", C3), ("Laurell", C4)]:
        pts = [r for r in rev if r["set"] == set_name and "10^{-4}" in r["hw"] and "mu" not in r["hw"]]
        for r in pts:
            b.plot(r["logical"], r["tstates"], "o", ms=4.5, color=col, mec="white", mew=0.8, zorder=4)
            dy = {"Winter": 0.75, "Ran": 1.3}.get(set_name, 1.0)  # keep close labels apart
            b.text(r["logical"] * 0.8, r["tstates"] * dy, set_name, fontsize=5, color=INK,
                   va="center", ha="right")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(10, 1e4)
    b.set_xticks([1e1, 1e2, 1e3, 1e4])
    b.set_ylim(1e5, 1e10)
    b.set_xlabel("logical qubits")
    b.set_ylabel("gates per shot")
    b.spines[["top", "right"]].set_visible(False)
    b.set_title("(b)", fontsize=7, loc="left", color=INK)
    save(fig, f"fig4_india_{params}")


def fig5(backend=None):
    """Hardware check: staggered magnetization after a Neel quench, exact vs
    noiseless Trotter vs the (emulated) device; also writes the numbers the
    text quotes to paper/ibm_numbers.tex."""
    if backend is None:  # prefer a real-device run over the emulation
        runs = sorted((ROOT / "data").glob("ibm_*.json"))
        device = [r for r in runs if not r.stem.startswith("ibm_fake_")]
        if not (device or runs):
            return
        f = (device or runs)[0]
    else:
        f = ROOT / "data" / f"ibm_{backend}.json"
    d = json.loads(f.read_text())
    t = np.array(d["times"])
    sign = 1 - 2 * (np.arange(d["N"]) % 2)  # +1 on A, -1 on B (Neel pattern)
    ms = {k: np.array(d[k]) @ sign / d["N"] for k in ("m_exact", "m_trotter", "m_device")}
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.plot(t, ms["m_exact"], color=C1, lw=2, label="exact")
    ax.plot(t, ms["m_trotter"], color=C3, lw=1.5, ls=(0, (4, 2)), label="Trotter circuit, noiseless")
    ax.plot(t, ms["m_device"], color=C2, lw=1.8, marker="o", ms=3.5,
            label="Trotter circuit, " + ("emulated " if d["emulated"] else "") + "device")
    ax.set_xlabel("time $t$ (meV$^{-1}$)")
    ax.set_ylabel("staggered magnetization")
    ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6, loc="upper right")
    save(fig, "fig5_hardware")
    ratio = ms["m_device"][1:] / ms["m_exact"][1:]
    gates = np.array(d["two_qubit_gates"][1:])
    k1 = 0
    macros = {
        "hwGatesStep": str(gates[0]), "hwGatesMax": str(gates[-1]),
        "hwErrStep": f"{d['err_device'][1]:.2f}",
        "hwErrMax": f"{max(d['err_device']):.2f}",
        "hwTrotErrMax": f"{max(d['err_trotter']):.2f}",
        "hwKeepLast": f"{100 * ratio[-1]:.0f}",
        "hwTmax": f"{t[-1]:g}", "hwStepT": f"{t[1]:g}",
        "hwShots": str(d["shots"]),
        "hwFracT": f"{100 * t[1] / 17.505:.1f}",
        "hwBackend": d["backend"].replace("fake_", "ibm_").replace("_", "\\_"),
        "hwSource": ("an emulator with that processor's published noise calibration"
                     if d["emulated"] else "the device itself"),
        "hwNote": " (not yet a device run)" if d["emulated"] else "",
    }
    with open(ROOT / "paper" / "ibm_numbers.tex", "w") as fh:
        fh.write("% generated by figures/make_figures.py (fig5) -- do not edit by hand\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="winter2017")
    ap.add_argument("--N", type=int, default=18, help="cluster for the spectrum figure")
    a = ap.parse_args(argv)
    fig1()
    fig2(a.params, a.N)
    fig4(a.params)
    fig5()


if __name__ == "__main__":
    main()
