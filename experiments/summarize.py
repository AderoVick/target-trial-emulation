"""Summarise the raw replicate tables in results/.

    python experiments/summarize.py [--dir results]

Reads raw_est.csv.gz, raw_diag.csv.gz, truth.json and run_meta.json (run_study.py writes them) and writes

* summary_estimators.csv: by scenario, estimator and target (risk under each strategy, their
  difference), the bias, its Monte Carlo standard error, the empirical and average model-based standard
  errors, the root mean squared error, the coverage of 95% intervals (with its Monte Carlo standard
  error), the average interval width and, for the difference, the share of intervals excluding zero;
* summary_nco.csv: by scenario, the negative-control difference under the proposed estimator and the
  share of its 95% intervals that exclude zero (the check "fires");
* summary_diag.csv: positivity diagnostics (largest weight, share of weights truncated, share of patients
  still following each strategy at the end) and outcome rates, by scenario;
* key_numbers.json: the study's size and run time.

Performance measures follow Morris, White and Crowther (2019).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ttemu.estimators import ESTIMATORS, PROPOSED  # noqa: E402
from ttemu.world import SCENARIOS  # noqa: E402


def summarise_est(est: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, e, t), g in est.groupby(["scenario", "estimator", "target"], sort=False):
        n = len(g)
        err = g.estimate - g.truth
        cover = (g.lo <= g.truth) & (g.truth <= g.hi)
        excl0 = (g.lo > 0) | (g.hi < 0)
        rows.append({"scenario": s, "estimator": e, "target": t, "reps": n, "truth": g.truth.mean(),
                     "mean_estimate": g.estimate.mean(), "bias": err.mean(), "bias_se": err.std(ddof=1) / np.sqrt(n),
                     "emp_se": g.estimate.std(ddof=1), "model_se": g.se.mean(),
                     "se_ratio": g.se.mean() / g.estimate.std(ddof=1), "rmse": np.sqrt((err ** 2).mean()),
                     "coverage": 100 * cover.mean(), "coverage_se": 100 * np.sqrt(cover.mean() * (1 - cover.mean()) / n),
                     "width": (g.hi - g.lo).mean(), "excl0": 100 * excl0.mean(),
                     # median: a replicate running while the machine was suspended has an inflated time
                     "seconds": g.seconds.median()})
    out = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(SCENARIOS)}
    eorder = {e: i for i, e in enumerate(ESTIMATORS)}
    torder = {"r70": 0, "r80": 1, "rd": 2, "nco_rd": 3}
    return out.sort_values(["scenario", "target", "estimator"],
                           key=lambda c: c.map(order) if c.name == "scenario" else
                           (c.map(torder) if c.name == "target" else c.map(eorder))).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results"))
    d = Path(ap.parse_args().dir)
    est = pd.read_csv(d / "raw_est.csv.gz")
    diag = pd.read_csv(d / "raw_diag.csv.gz")
    meta = json.loads((d / "run_meta.json").read_text())
    truth = json.loads((d / "truth.json").read_text())
    se = summarise_est(est[est.target != "nco_rd"])
    se.to_csv(d / "summary_estimators.csv", index=False)
    nco = est[est.target == "nco_rd"]
    sn = (nco.assign(fire=(nco.lo > 0) | (nco.hi < 0), err=nco.estimate - nco.truth)
          .groupby("scenario", sort=False)
          .agg(reps=("rep", "size"), truth=("truth", "mean"), mean_estimate=("estimate", "mean"),
               emp_se=("estimate", "std"), model_se=("se", "mean"), fire=("fire", "mean"))
          .reset_index())
    sn["fire"] *= 100
    sn["fire_se"] = np.sqrt(sn.fire / 100 * (1 - sn.fire / 100) / sn.reps) * 100
    # does a cohort's negative-control estimate track the error of its own main estimate?
    main = est[(est.target == "rd") & (est.estimator == PROPOSED)].set_index(["scenario", "rep"])
    ctrl = nco[nco.estimator == PROPOSED].set_index(["scenario", "rep"])
    pair = pd.DataFrame({"err": main.estimate - main.truth, "nco": ctrl.estimate}).dropna()
    corr = pair.groupby(level="scenario").apply(lambda g: g.err.corr(g.nco)).rename("corr_err")
    sn = sn.merge(corr, left_on="scenario", right_index=True, how="left")
    sn.to_csv(d / "summary_nco.csv", index=False)
    num = diag.drop(columns=["rep"]).groupby("scenario", sort=False)
    sd = num.mean().reset_index()
    cap = 1 / meta["g_min"]
    for c in [c for c in diag.columns if "wmax" in c]:
        sd[c + "_max"] = num[c].max().values
        sd[c + "_atcap"] = num[c].apply(lambda x: (x >= cap * (1 - 1e-9)).mean()).values   # cohorts at the cap
    sd.to_csv(d / "summary_diag.csv", index=False)
    # Wall time awake: run_meta.json records any time the machine spent suspended during the run.
    awake = meta["seconds"] - meta.get("seconds_suspended", 0.0)
    key = {"reps": meta["reps"], "replicates": int(sum(meta["reps"].values())), "boot": meta["boot"],
           "truth_n": truth["n"], "minutes": round((awake + meta["seconds_truth"]) / 60),
           "minutes_suspended": round(meta.get("seconds_suspended", 0.0) / 60),
           "workers": meta["workers"],
           "seconds_per_replicate": round(awake * meta["workers"] / sum(meta["reps"].values()), 1)}
    (d / "key_numbers.json").write_text(json.dumps(key, indent=2))
    pd.set_option("display.width", 220)
    cols = ["scenario", "estimator", "target", "truth", "bias", "bias_se", "emp_se", "se_ratio", "rmse", "coverage",
            "width", "excl0"]
    print(se[se.target == "rd"][cols].round(4).to_string(index=False))
    print(se[se.target != "rd"][cols].round(4).to_string(index=False))
    print(sn.round(4).to_string(index=False))
    print(sd.round(3).to_string(index=False))
    print(key)


if __name__ == "__main__":
    main()
