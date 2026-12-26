"""One replicate of the simulation study: simulate a cohort, then estimate the three-year MACE risk
under each strategy, and their difference, with every estimator; and, with the proposed estimator,
the same contrast for the negative-control outcome.

``run_replicate(scenario, rep, truth)`` returns two tables (lists of rows): ``est``, one row per
estimator and target (``r70``, ``r80``: risks under the strategies; ``rd``: their difference;
``nco_rd``: the negative-control difference), with the estimate, its standard error, 95% interval and
the truth; and ``diag``, positivity diagnostics and timings.
"""
from __future__ import annotations

import time

import numpy as np

from .estimators import (ESTIMATORS, PROPOSED, _folds, glm_factories, interval, point_estimates, prepare,
                         sl_factories, tmle)
from .world import SCENARIOS, SEED, THETAS, make_cohort, true_risks

BOOT = 50
LABELS = {
    "unadjusted": "Per-protocol, unweighted",
    "ipw": "Inverse probability weighting",
    "ice": "Sequential regression (g-computation)",
    "tmle": "Longitudinal TMLE, main-term models",
    "tmle_sl": "Proposed: cross-fitted TMLE with an ensemble",
}
TARGETS = ("r70", "r80", "rd")


def truth_for(scenario: str, n: int = 1_000_000) -> dict:
    t = true_risks(scenario, THETAS, n=n)
    lo, hi = THETAS
    return {"r70": t[("mace", lo)], "r80": t[("mace", hi)], "rd": t[("mace", lo)] - t[("mace", hi)],
            "natural": t[("mace", "natural")], "nco_r70": t[("nco", lo)], "nco_r80": t[("nco", hi)],
            "nco_rd": t[("nco", lo)] - t[("nco", hi)]}


def _row(scenario, rep, est, target, value, se, truth, seconds):
    lo, hi = interval(value, se)
    return {"scenario": scenario, "rep": rep, "estimator": est, "target": target, "estimate": value, "se": se,
            "lo": lo, "hi": hi, "truth": truth[target], "seconds": seconds}


def run_replicate(scenario: str, rep: int, truth: dict, boot: int = BOOT) -> dict[str, list[dict]]:
    s = SCENARIOS[scenario]
    cohort = make_cohort(s, rep)
    data = prepare(cohort, "mace")
    n = data.n
    lo_t, hi_t = THETAS
    est_rows, diag = [], {"scenario": scenario, "rep": rep, "n": n,
                          "mace": float(cohort.Y.any(axis=1).mean()), "lost": float(cohort.C.any(axis=1).mean()),
                          "treated": float(cohort.A.any(axis=1).mean())}
    # unweighted, weighted and g-computation: bootstrap intervals over patients
    t0 = time.perf_counter()
    pe = point_estimates(data, THETAS)
    rng = np.random.default_rng([SEED, rep, 77])
    boots = [point_estimates(data.take(rng.integers(0, n, n)), THETAS) for _ in range(boot)]
    secs = (time.perf_counter() - t0) / 3
    for e in ("unadjusted", "ipw", "ice"):
        b = {th: np.array([x[(e, th)] for x in boots]) for th in THETAS}
        vals = {"r70": (pe[(e, lo_t)], b[lo_t]), "r80": (pe[(e, hi_t)], b[hi_t]),
                "rd": (pe[(e, lo_t)] - pe[(e, hi_t)], b[lo_t] - b[hi_t])}
        for tgt, (v, bs) in vals.items():
            est_rows.append(_row(scenario, rep, e, tgt, v, bs.std(ddof=1), truth, secs))
    # targeted estimators: influence-curve intervals
    folds = _folds(n, SEED + rep)
    g_sl = None
    for e, fac in (("tmle", glm_factories()), ("tmle_sl", sl_factories(folds))):
        t0 = time.perf_counter()
        res, g = tmle(data, THETAS, fac)
        secs = time.perf_counter() - t0
        if e == PROPOSED:
            g_sl = g
        r7, r8 = res[lo_t], res[hi_t]
        for tgt, v, ic in (("r70", r7["psi"], r7["eic"]), ("r80", r8["psi"], r8["eic"]),
                           ("rd", r7["psi"] - r8["psi"], r7["eic"] - r8["eic"])):
            est_rows.append(_row(scenario, rep, e, tgt, v, ic.std() / np.sqrt(n), truth, secs))
        for th, key in ((lo_t, "70"), (hi_t, "80")):
            diag[f"{e}_trunc_{key}"] = res[th]["trunc"]
            diag[f"{e}_wmax_{key}"] = res[th]["wmax"]
            diag[f"follow_{key}"] = res[th]["follow_end"]
    # negative control, with the proposed estimator and its treatment and follow-up models
    t0 = time.perf_counter()
    dn = prepare(cohort, "nco")
    res, _ = tmle(dn, THETAS, sl_factories(folds), g=g_sl)
    v = res[lo_t]["psi"] - res[hi_t]["psi"]
    ic = res[lo_t]["eic"] - res[hi_t]["eic"]
    est_rows.append(_row(scenario, rep, PROPOSED, "nco_rd", v, ic.std() / np.sqrt(n), truth,
                         time.perf_counter() - t0))
    return {"est": est_rows, "diag": [diag]}


__all__ = ["run_replicate", "truth_for", "ESTIMATORS", "PROPOSED", "LABELS", "TARGETS", "BOOT"]
