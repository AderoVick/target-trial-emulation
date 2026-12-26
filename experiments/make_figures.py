"""Figures for the paper and website, from results/ (summarize.py and export_demo.py write them).

    python experiments/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))

from ttemu.estimators import ESTIMATORS, G_MIN, PROPOSED  # noqa: E402
from ttemu.world import SCENARIOS, THETAS  # noqa: E402

INK, GREY = "#222222", "#8a8a8a"
# Okabe-Ito colours (colour-blind safe); every estimator also has its own marker
STYLE = {
    "unadjusted": ("#8a8a8a", "s", "Per-protocol, unweighted"),
    "ipw": ("#0072B2", "o", "Inverse probability weighting"),
    "ice": ("#56B4E9", "^", "G-computation (sequential regression)"),
    "tmle": ("#E69F00", "v", "TMLE, main-term models"),
    "tmle_sl": ("#D55E00", "D", "Proposed: cross-fitted TMLE, ensemble"),
}
SCEN_SHORT = {"base": "Base", "nonlinear": "Nonlinear", "strict": "Strict guideline", "hidden": "Hidden frailty",
              "small": "Small cohort (1,500)"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "savefig.dpi": 160, "figure.dpi": 100, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    })


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches=None)
    plt.close(fig)


def fig1_strategies(demo: dict):
    """The true risk under every threshold, what the unweighted and weighted analyses of one cohort
    estimate, and how many patients the data still follow under each strategy."""
    c = demo["curve"]
    th = np.array(c["theta"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.26})
    fig.subplots_adjust(left=0.07, right=0.945, top=0.84, bottom=0.13)
    a1.plot(th, 100 * np.array(c["truth"]), color=INK, lw=2,
            label=f"truth ({c['truth_n']:,} simulated patients each)", zorder=3)
    a1.axhline(100 * c["natural"], color=GREY, lw=1.1, ls=(0, (5, 3)))
    a1.text(th[0] + 0.03, 100 * c["natural"], "clinicians decide (natural course)", va="bottom", fontsize=9,
            color="#555555")
    a1.axhline(100 * c["never"], color=GREY, lw=1.1, ls=(0, (1, 2)))
    a1.text(th[0] + 0.03, 100 * c["never"], "never intensify", va="bottom", fontsize=9, color="#555555")
    for e in ("unadjusted", "ipw"):
        col, mk, lab = STYLE[e]
        a1.plot(th, 100 * np.array(c[e]), mk, color=col, ms=6.5, mew=1.3, mfc="white" if e == "unadjusted" else col,
                label=f"{lab.lower()}, one cohort of {demo['cohort_n']:,}", zorder=4)
    for t in THETAS:
        a1.axvline(t, color="#D55E00", lw=0.9, alpha=0.6, zorder=1)
    a1.set_xlabel("θ: intensify at the first visit with a measured marker of at least θ (%)")
    a1.set_ylabel("three-year risk of MACE (%)")
    a1.set_title("Risk under each strategy")
    a1.legend(loc="lower right", frameon=False, fontsize=9)
    a1.set_xlim(th[0] - 0.08, th[-1] + 0.08)
    a2.plot(th, 100 * np.array(c["follow"]), "o-", color="#0072B2", ms=5, lw=1.4)
    a2.set_ylim(0, 100)
    a2.set_xlabel("θ (%)")
    a2.set_ylabel("still following at the last quarter (%)")
    a2.set_title("Patients the data can follow")
    for t in THETAS:
        a2.axvline(t, color="#D55E00", lw=0.9, alpha=0.6)
    ax2 = a2.twinx()
    ax2.plot(th, c["wmax"], "s--", color="#8a8a8a", ms=4, lw=1)
    ax2.set_ylim(0, 1.05 / G_MIN)
    ax2.set_ylabel("largest weight (grey)", color="#555555")
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    fig.text(0.012, 0.975, "Intensify early or late? The target trial's estimand, and what the data can support "
                           "(base scenario, replicate 0)", ha="left", va="top", fontsize=11.5, fontweight="bold")
    save(fig, "fig1_strategies.png")


def fig2_performance(se: pd.DataFrame):
    """Bias and coverage for the risk difference, estimator by scenario."""
    q = se[se.target == "rd"]
    scen = [s for s in SCENARIOS if s in set(q.scenario)]
    fig, axes = plt.subplots(2, len(scen), figsize=(12.5, 6.4), sharey=True)
    fig.subplots_adjust(left=0.255, right=0.99, top=0.83, bottom=0.09, wspace=0.14, hspace=0.62)
    y = np.arange(len(ESTIMATORS))[::-1]
    blim = np.nanmax(np.abs(100 * q.bias) + 196 * q.bias_se) * 1.08
    clo = max(0, np.floor(min(q.coverage - 1.96 * q.coverage_se) / 10) * 10 - 2)
    for j, s in enumerate(scen):
        r = q[q.scenario == s].set_index("estimator")
        a, b = axes[0, j], axes[1, j]
        a.axvline(0, color=GREY, lw=0.9)
        b.axvline(95, color=GREY, lw=0.9)
        for yy, e in zip(y, ESTIMATORS):
            col, mk, _ = STYLE[e]
            a.errorbar(100 * r.loc[e, "bias"], yy, xerr=196 * r.loc[e, "bias_se"], fmt=mk, color=col, ms=7, mew=1.4,
                       lw=1.6, capsize=0)
            b.errorbar(r.loc[e, "coverage"], yy, xerr=1.96 * r.loc[e, "coverage_se"], fmt=mk, color=col, ms=7,
                       mew=1.4, lw=1.6, capsize=0)
        truth = f"{100 * r.truth.iloc[0]:.2f}".replace("-", "\u2212")
        a.set_title(f"{SCEN_SHORT[s]}\ntruth {truth}", fontsize=10)
        a.set_xlim(-blim, blim)
        b.set_xlim(clo, 100.5)
        a.set_xlabel("bias (points)", fontsize=9.5)
        b.set_xlabel("coverage (%)", fontsize=9.5)
    for ax in axes[:, 0]:
        ax.set_yticks(y)
        ax.set_yticklabels([STYLE[e][2] for e in ESTIMATORS])
        ax.tick_params(axis="y", length=0)
    for i, text in enumerate(("Bias of the risk difference (7.0 minus 8.0), percentage points",
                              "Coverage of nominal 95% intervals")):
        box = axes[i, 0].get_position()
        fig.text(0.012, box.y1 + 0.075, text, fontsize=11.5, fontweight="bold", color=INK, va="bottom")
    fig.text(0.012, 0.985, "Mean over each scenario's simulated cohorts, with 95% Monte Carlo intervals",
             ha="left", va="top", fontsize=10.5, color="#444444")
    save(fig, "fig2_performance.png")


def fig3_distributions(est: pd.DataFrame):
    """Every cohort's estimate of the risk difference, against the truth."""
    q = est[est.target == "rd"]
    scen = [s for s in SCENARIOS if s in set(q.scenario)]
    fig, axes = plt.subplots(1, len(scen), figsize=(12.5, 5.0), sharey=True)
    fig.subplots_adjust(left=0.255, right=0.99, top=0.83, bottom=0.12, wspace=0.1)
    y = np.arange(len(ESTIMATORS))[::-1]
    rng = np.random.default_rng(0)
    vals = 100 * q.estimate
    lim = (np.nanpercentile(vals, 0.5) - 0.3, np.nanpercentile(vals, 99.5) + 0.3)
    for ax, s in zip(axes, scen):
        r = q[q.scenario == s]
        truth = 100 * r.truth.iloc[0]
        ax.axvline(0, color=GREY, lw=0.8)
        ax.axvline(truth, color=INK, lw=1.4, ls=(0, (4, 2)))
        for yy, e in zip(y, ESTIMATORS):
            col, mk, _ = STYLE[e]
            v = 100 * r[r.estimator == e].estimate.to_numpy()
            inside = (v >= lim[0]) & (v <= lim[1])
            ax.scatter(v[inside], yy + rng.uniform(-0.25, 0.25, inside.sum()), s=7, color=col, alpha=0.4, lw=0)
            ax.plot([np.median(v)] * 2, [yy - 0.33, yy + 0.33], color=INK, lw=2)
            if (~inside).any():
                ax.text(lim[1], yy + 0.3, f"+{(~inside).sum()} off scale", ha="right", fontsize=8, color="#555555")
        ax.set_title(SCEN_SHORT[s], fontsize=10)
        ax.set_xlim(*lim)
        ax.set_xlabel("estimate (points)", fontsize=9.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([STYLE[e][2] for e in ESTIMATORS])
    axes[0].tick_params(axis="y", length=0)
    fig.text(0.012, 0.975, "Every simulated cohort's estimate of the risk difference (dashed line: truth; black bar: "
                           "median)", ha="left", va="top", fontsize=11.5, fontweight="bold")
    save(fig, "fig3_distributions.png")


def fig4_negative_control(est: pd.DataFrame, sn: pd.DataFrame):
    """The negative-control difference by scenario, and how it tracks the error in the main estimate."""
    p = est[est.estimator == PROPOSED]
    nco = p[p.target == "nco_rd"].set_index(["scenario", "rep"])
    rd = p[p.target == "rd"].set_index(["scenario", "rep"])
    scen = [s for s in SCENARIOS if s in set(nco.index.get_level_values(0))]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})
    fig.subplots_adjust(left=0.13, right=0.985, top=0.84, bottom=0.13)
    y = np.arange(len(scen))[::-1]
    rng = np.random.default_rng(1)
    fire = sn.set_index("scenario").fire
    a1.axvline(0, color=INK, lw=1.2)
    for yy, s in zip(y, scen):
        r = nco.loc[s]
        hit = ((r.lo > 0) | (r.hi < 0)).to_numpy()
        v = 100 * r.estimate.to_numpy()
        jit = yy + rng.uniform(-0.27, 0.27, v.size)
        a1.scatter(v[~hit], jit[~hit], s=8, color="#0072B2", alpha=0.4, lw=0)
        a1.scatter(v[hit], jit[hit], s=10, color="#D55E00", alpha=0.75, lw=0)
        a1.text(1.0, yy, f"fires in\n{fire[s]:.0f}%", transform=a1.get_yaxis_transform(), ha="right", va="center",
                fontsize=9, color=INK, linespacing=1.1)
    a1.set_yticks(y)
    a1.set_yticklabels([SCEN_SHORT[s] for s in scen])
    a1.tick_params(axis="y", length=0)
    lim = np.nanmax(np.abs(100 * nco.estimate)) * 1.05
    a1.set_xlim(-lim, lim * 1.4)
    a1.set_xlabel("negative-control difference, 7.0 minus 8.0 (points)")
    a1.set_title("Every cohort's estimate (orange: 95% interval excludes 0)", fontsize=10)
    for s, col, mk in (("base", "#0072B2", "o"), ("hidden", "#D55E00", "D")):
        if s not in scen:
            continue
        x = 100 * nco.loc[s].estimate
        e = 100 * (rd.loc[s].estimate - rd.loc[s].truth)
        a2.scatter(x, e.reindex(x.index), s=14, color=col, marker=mk, alpha=0.55, lw=0, label=SCEN_SHORT[s])
    a2.axhline(0, color=GREY, lw=0.8)
    a2.axvline(0, color=GREY, lw=0.8)
    a2.set_xlabel("negative-control difference (points)")
    a2.set_ylabel("error in the main estimate (points)")
    a2.set_title("Does the check track the bias? (proposed estimator)", fontsize=10)
    a2.legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(0.012, 0.975, "A negative-control outcome as a warning light for unrecorded confounding",
             ha="left", va="top", fontsize=11.5, fontweight="bold")
    save(fig, "fig4_negative_control.png")


def main():
    style()
    se = pd.read_csv(RESULTS / "summary_estimators.csv")
    sn = pd.read_csv(RESULTS / "summary_nco.csv")
    est = pd.read_csv(RESULTS / "raw_est.csv.gz")
    demo = json.loads((RESULTS / "demo.json").read_text(encoding="utf-8"))
    fig1_strategies(demo)
    fig2_performance(se)
    fig3_distributions(est)
    fig4_negative_control(est, sn)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
