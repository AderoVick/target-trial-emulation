"""Run the full simulation study and write the raw replicate tables to results/.

    python experiments/run_study.py --reps 200 --workers 11

First computes each scenario's true risks from 1,000,000 simulated patients per strategy (with no
loss to follow-up) and writes results/truth.json; then simulates the replicate cohorts and runs every
estimator on each. Replicate r uses the same seed in every scenario, so the scenarios differ only in
what the scenario changes. Any replicate can be rerun on its own with
ttemu.study.run_replicate(scenario, r, truth).

A checkpoint is written every 20 replicates; --resume keeps the replicates in the checkpoint and runs
only the rest, with the same results as an uninterrupted run.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one BLAS thread per worker process

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ttemu.estimators import ESTIMATORS, G_MIN, PROPOSED  # noqa: E402
from ttemu.study import BOOT, run_replicate, truth_for  # noqa: E402
from ttemu.world import SCENARIOS, THETAS  # noqa: E402

TABLES = ("est", "diag")


def _truth(args):
    scenario, n = args
    return scenario, truth_for(scenario, n=n)


def _job(args):
    scenario, rep, truth, boot = args
    try:
        return run_replicate(scenario, rep, truth, boot=boot)
    except Exception as err:  # name the replicate, so it can be rerun on its own
        raise RuntimeError(f"replicate {(scenario, rep)} failed: {err!r}") from err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="200", help="one number for every scenario, or scenario=number pairs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=BOOT, help="bootstrap resamples for the non-targeted estimators")
    ap.add_argument("--truth-n", type=int, default=1_000_000, help="simulated patients per strategy for the truth")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if "=" in args.reps:
        reps = {k: int(v) for k, v in (p.split("=") for p in args.reps.split(","))}
    else:
        reps = {s: int(args.reps) for s in SCENARIOS}
    scenarios = [s for s in SCENARIOS if s in reps]
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    truth_path = out / "truth.json"
    truths = {}
    if args.resume and truth_path.exists():
        truths = json.loads(truth_path.read_text())["truth"]
    todo = [s for s in scenarios if s not in truths]
    if todo:
        with ProcessPoolExecutor(min(args.workers, len(todo))) as ex:
            for s, t in ex.map(_truth, [(s, args.truth_n) for s in todo]):
                truths[s] = t
        truth_path.write_text(json.dumps({"n": args.truth_n, "truth": truths}, indent=2))
    secs_truth = time.perf_counter() - t0
    print(f"truth: {secs_truth:.0f} s", flush=True)

    jobs = [(s, r) for r in range(max(reps.values())) for s in scenarios if r < reps[s]]
    tables = {k: [] for k in TABLES}
    partial_meta = out / "run_meta.partial.json"
    seconds_before = 0.0
    if args.resume and all((out / f"raw_{k}.partial.csv.gz").exists() for k in TABLES):
        for k in TABLES:
            tables[k] = pd.read_csv(out / f"raw_{k}.partial.csv.gz").to_dict("records")
        done = {(row["scenario"], int(row["rep"])) for row in tables["diag"]}
        jobs = [j for j in jobs if j not in done]
        if partial_meta.exists():
            seconds_before = float(json.loads(partial_meta.read_text())["seconds"])
        print(f"resuming: {len(done)} replicates kept, {len(jobs)} to run", flush=True)

    def write(suffix=""):
        for k, rows in tables.items():
            pd.DataFrame(rows).to_csv(out / f"raw_{k}{suffix}.csv.gz", index=False)

    t1 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(_job, [(s, r, truths[s], args.boot) for s, r in jobs], chunksize=1), 1):
            for k in TABLES:
                tables[k] += res[k]
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} replicates, {time.perf_counter() - t1:.0f} s", flush=True)
                if i < len(jobs):
                    write(".partial")
                    partial_meta.write_text(json.dumps({"seconds": seconds_before + time.perf_counter() - t1}))
    write()
    for k in TABLES:
        (out / f"raw_{k}.partial.csv.gz").unlink(missing_ok=True)
    partial_meta.unlink(missing_ok=True)
    meta = dict(reps=reps, scenarios=scenarios, thetas=list(THETAS), estimators=list(ESTIMATORS), proposed=PROPOSED,
                boot=args.boot, g_min=G_MIN, truth_n=args.truth_n, seconds_truth=round(secs_truth, 1),
                seconds=round(seconds_before + time.perf_counter() - t1, 1), workers=args.workers,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print("done", meta)


if __name__ == "__main__":
    main()
