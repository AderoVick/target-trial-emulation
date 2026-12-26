"""Export the data behind the interactive page to results/demo.json.

    python experiments/export_demo.py [--workers 8] [--truth-n 1000000]

Three parts:

* ``sample``: all 6,000 patients of the base scenario's first simulated cohort (replicate 0), with
  each quarter's measured marker (truncated to 0.01, so that every comparison with a threshold on
  that grid is unchanged), treatment and outcome, and each quarter's fitted
  probabilities of intensification and of loss to follow-up (to 0.0001) from the main-term models
  that the IPW estimator uses. The page re-weights these patients for any threshold in the browser.
* ``check``: the unweighted and weighted risks of the same patients at the study's two thresholds,
  computed by the package from exactly the exported (rounded) numbers, for the page to compare with
  its own arithmetic; and the same risks from the unrounded data, as the study computed them.
* ``curve``: the true three-year risk of MACE if everyone followed "intensify at the first visit with
  a marker of at least theta", for theta from 6.5 to 9.5, and if no one were intensified, from
  ``--truth-n`` simulated patients per strategy with no loss to follow-up; the natural course; and
  the unweighted and IPW estimates from the whole replicate-0 cohort at each threshold (Figure 1).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ttemu.estimators import (G_MIN, aalen_johansen, cum_g, fit_g, glm_factories, point_estimates,  # noqa: E402
                              prepare, regime, weights)
from ttemu.world import K, SCENARIOS, THETAS, make_cohort, true_risks  # noqa: E402

N_SAMPLE = SCENARIOS["base"].n
GRID = tuple(round(6.5 + 0.25 * i, 2) for i in range(13))     # 6.5, 6.75, ..., 9.5
STATUS = {"none": 0, "mace": 1, "death": 2, "lost": 3}


def _truth(theta_n):
    theta, n = theta_n
    t = true_risks("base", (theta,), n=n)
    return theta, t[("mace", theta)], t[("mace", "natural")]


def _encode(data, pA, pC, idx):
    """Column arrays for the sample, ragged by each patient's last quarter at risk."""
    out = {k: [] for k in ("L", "s", "a", "m", "pa", "pc")}
    for i in idx:
        R = data.R[i]
        L = int(np.flatnonzero(R).max())
        s = ("mace" if data.E[i, L] else "death" if data.F[i, L] else "lost" if data.C[i, L] else "none")
        a = np.flatnonzero(data.A[i, :L + 1])
        out["L"].append(L)
        out["s"].append(STATUS[s])
        out["a"].append(int(a[0]) if a.size else -1)
        # truncated, not rounded: m >= theta survives for every theta on the 0.01 grid
        out["m"].append([None if not data.V[i, k] else int(np.floor(100 * data.M[i, k])) for k in range(L + 1)])
        out["pa"].append([None if np.isnan(pA[i, k]) else int(round(1e4 * pA[i, k])) for k in range(L + 1)])
        out["pc"].append([int(round(1e4 * pC[i, k])) for k in range(L + 1)])
    return out


def _decoded(enc):
    """The rounded markers and probabilities, back as (n, K) arrays."""
    n = len(enc["L"])
    M = np.full((n, K), np.nan)
    pA = np.full((n, K), np.nan)
    pC = np.zeros((n, K))
    for i in range(n):
        for k, (m, a, c) in enumerate(zip(enc["m"][i], enc["pa"][i], enc["pc"][i])):
            M[i, k] = np.nan if m is None else m / 100
            pA[i, k] = np.nan if a is None else a / 1e4
            pC[i, k] = c / 1e4
    return M, pA, pC


def _featured(data):
    """A few sample patients whose histories show how cloning and censoring work."""
    picks = []
    used = set()

    def first(label, cond):
        for i in range(data.n):
            if i not in used and cond(i):
                used.add(i)
                picks.append({"i": i, "label": label})
                return

    mk = np.nan_to_num(data.M, nan=-np.inf)
    a_start = np.where(data.A.any(axis=1), data.A.argmax(axis=1), -1)
    first("Intensified at a marker between 7.0 and 8.0",
          lambda i: a_start[i] >= 1 and 7.0 <= mk[i, a_start[i]] < 8.0 and data.R[i, -1])
    first("Marker of 8.0 or more at a visit, not intensified until later",
          lambda i: any(mk[i, k] >= 8.0 and not data.A[i, k] for k in range(K)) and a_start[i] > 0)
    first("Never reached 7.0 and never intensified",
          lambda i: (mk[i] < 7.0).all() and a_start[i] < 0 and data.R[i, -1])
    first("Cardiovascular event while following both strategies",
          lambda i: data.E[i].any() and a_start[i] < 0 and (mk[i] < 7.0).all())
    first("Intensified below 7.0",
          lambda i: a_start[i] >= 0 and mk[i, a_start[i]] < 7.0)
    first("Lost to follow-up", lambda i: data.C[i].any() and (mk[i] < 7.0).all())
    return picks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--truth-n", type=int, default=1_000_000)
    args = ap.parse_args()
    t0 = time.perf_counter()
    cohort = make_cohort("base", 0)
    data = prepare(cohort, "mace")
    _, fa, fc = glm_factories()
    pA, pC = fit_g(data, fa, fc)
    idx = np.arange(N_SAMPLE)
    enc = _encode(data, pA, pC, idx)
    # the sample, with exactly the numbers the page will use
    sub = data.take(idx)
    M, pA_r, pC_r = _decoded(enc)
    assert np.array_equal(np.isfinite(M), sub.V), "visits do not round-trip"
    sub.M = M
    check = {}
    for th in THETAS:
        reg = regime(sub, th)
        cg = cum_g(sub, reg, pA_r, pC_r)
        check[str(th)] = {"unadjusted": aalen_johansen(sub, reg, np.ones(sub.R.shape)),
                          "ipw": aalen_johansen(sub, reg, weights(cg)),
                          "follow_end": float((reg.follow & sub.R)[:, -1].mean()),
                          "wmax": float(weights(cg)[sub.R & reg.follow & ~sub.C].max())}
    # the whole replicate-0 cohort at every threshold, for Figure 1
    pe = point_estimates(data, GRID, which=("unadjusted", "ipw"))
    for th in THETAS:     # as the study computed them, before rounding
        check[str(th)]["study_unadjusted"] = pe[("unadjusted", th)]
        check[str(th)]["study_ipw"] = pe[("ipw", th)]
    follow, wmax = [], []
    for th in GRID:
        reg = regime(data, th)
        h = weights(cum_g(data, reg, pA, pC))
        follow.append(float((reg.follow & data.R)[:, -1].mean()))
        wmax.append(float(h[data.R & reg.follow & ~data.C].max()))
    with ProcessPoolExecutor(args.workers) as ex:
        tr = list(ex.map(_truth, [(th, args.truth_n) for th in GRID + (float("inf"),)]))
    natural = tr[0][2]
    curve = {"theta": list(GRID), "truth": [r for _, r, _ in tr[:-1]], "never": tr[-1][1], "natural": natural,
             "unadjusted": [pe[("unadjusted", th)] for th in GRID], "ipw": [pe[("ipw", th)] for th in GRID],
             "follow": follow, "wmax": wmax, "truth_n": args.truth_n}
    demo = {"scenario": "base", "label": SCENARIOS["base"].label, "rep": 0, "cohort_n": int(data.n),
            "n": N_SAMPLE, "K": K, "thetas": list(THETAS), "g_min": G_MIN,
            "status": {v: k for k, v in STATUS.items()}, "sample": enc, "featured": _featured(sub),
            "check": check, "curve": curve}
    out = ROOT / "results" / "demo.json"
    out.write_text(json.dumps(demo, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"{out} written ({out.stat().st_size / 1e3:.0f} kB) in {time.perf_counter() - t0:.0f} s")
    print(json.dumps(check, indent=1))
    print("truth", [round(x, 4) for x in curve["truth"]], "never", round(curve["never"], 4),
          "natural", round(natural, 4))


if __name__ == "__main__":
    main()
