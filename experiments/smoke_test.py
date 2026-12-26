"""An end-to-end check of the study pipeline in a few minutes, run in continuous integration.

    python experiments/smoke_test.py

Simulates the true risks from a small number of patients, runs one replicate of the small-cohort
scenario with every estimator (five bootstrap resamples instead of the study's 50), and checks that
every estimate is a probability or a difference of probabilities, that every interval contains its
estimate, that the positivity diagnostics are in range, and that the summary tables can be built from
the output.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from summarize import summarise_est  # noqa: E402
from ttemu.estimators import ESTIMATORS, G_MIN, PROPOSED  # noqa: E402
from ttemu.study import TARGETS, run_replicate, truth_for  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    truth = truth_for("small", n=100_000)
    assert 0 < truth["r70"] < truth["natural"] + 0.02 and truth["rd"] < 0, truth
    out = run_replicate("small", 0, truth, boot=5)
    est = pd.DataFrame(out["est"])
    diag = out["diag"][0]
    assert len(est) == len(ESTIMATORS) * len(TARGETS) + 1, len(est)
    assert np.isfinite(est[["estimate", "se", "lo", "hi"]].to_numpy()).all()
    risks = est[est.target.isin(["r70", "r80"])]
    assert ((risks.estimate > 0) & (risks.estimate < 1)).all(), risks
    assert (est.se > 0).all() and ((est.lo <= est.estimate) & (est.estimate <= est.hi)).all()
    assert (est[est.target == "rd"].estimate.abs() < 0.2).all()
    for e in ("tmle", PROPOSED):
        for t in ("70", "80"):
            assert 1 <= diag[f"{e}_wmax_{t}"] <= 1 / G_MIN + 1e-9, diag
            assert 0 <= diag[f"{e}_trunc_{t}"] <= 1
    assert 0 < diag["follow_70"] < 1 and 0 < diag["follow_80"] < 1
    se = summarise_est(est[est.target != "nco_rd"])
    assert len(se) == len(ESTIMATORS) * len(TARGETS)
    pd.set_option("display.width", 160)
    print(est[est.target == "rd"][["estimator", "estimate", "se", "lo", "hi", "truth"]].round(4).to_string(index=False))
    print(f"smoke test passed in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
