# Emulating the trial that was never run

**Targeted learning for treatment strategies in routine health records, and how to tell when to believe the answer**

Victor Odhiambo Adero · independent statistician · working paper, December 2026

[DOI 10.5281/zenodo.25655797](https://doi.org/10.5281/zenodo.25655797) · [Interactive analysis](https://aderovick.github.io/target-trial-emulation/#demo) · [Paper](https://aderovick.github.io/target-trial-emulation/paper.html) · [PDF](https://aderovick.github.io/target-trial-emulation/paper.pdf) · [Brief](https://aderovick.github.io/target-trial-emulation/brief.html)

When should a clinician add a second drug for a chronic disease: as soon as the marker reaches 7.0%, or not until 8.0%? A randomised trial of the *strategy* would answer it and is seldom run. This project writes down the protocol of that trial, emulates it from simulated longitudinal health records by cloning, censoring and weighting, and scores five estimators against the known truth across 1,000 simulated cohorts:

* **per-protocol, unweighted** (censor deviators, ignore why);
* **inverse probability weighting** with a weighted Aalen–Johansen estimator;
* **g-computation by sequential regression** (iterated conditional expectations);
* **longitudinal TMLE** with main-term models;
* **the proposed estimator:** longitudinal TMLE whose treatment, censoring and outcome models are cross-fitted ensembles (a small super learner), with influence-curve intervals.

Death from other causes is a competing event (total effect). Each analysis also reports positivity diagnostics and a **negative-control outcome**, an admission the treatment cannot cause, as a check for confounding the records do not capture.

## Key results

<!-- key-results:start -->
The table compares three-year cardiovascular event risk under two simulated strategies (intensify at 7.0% minus intensify at 8.0%). Each of the three scenarios shown has a true risk difference of −1.58 percentage points and 200 simulated cohorts of 6,000 patients.

| Estimator | Base: bias (coverage) | Strict guideline | Hidden frailty |
|---|---:|---:|---:|
| Per-protocol, unweighted | −0.27 (94.5%) | +0.16 (94.0%) | −1.52 (28.0%) |
| Inverse probability weighting | +0.06 (95.5%) | −0.11 (93.5%) | −1.18 (76.0%) |
| G-computation (sequential regression) | +0.02 (96.5%) | −0.15 (94.5%) | −1.13 (66.0%) |
| TMLE, main-term models | +0.05 (95.5%) | −0.05 (92.0%) | −1.08 (75.0%) |
| **Proposed: cross-fitted TMLE with an ensemble** | **+0.04 (96.5%)** | **−0.08 (93.0%)** | **−1.13 (76.5%)** |

Bias in percentage points; coverage of nominal 95% intervals in parentheses.

* **Negative-control check.** Applied to an admission that intensification cannot cause, the proposed estimator's 95% interval excluded zero in 48.5% of hidden-frailty cohorts and 7.0% of base cohorts.
* **Positivity.** Under the strict guideline the largest weight for the 8.0 strategy reached its cap of 100 in 97.5% of cohorts (base: 2.0%). The weighted and targeted estimates stayed nearly unbiased, but their spread rose by about a third and their intervals for the 8.0 strategy's risk covered 90.5% (weighting) and 91.0% (proposed).
* **Misspecified models.** With threshold effects and interactions that main-term models miss, main-term TMLE was biased by +0.27 points against a true −1.05; the proposed estimator's cross-fitted ensembles halved that, to +0.13.
* **Small cohorts** (1,500 patients) and the risks under each strategy are in the paper (Tables 3 to 5).
<!-- key-results:end -->

## What is in the repository

| Path | Contents |
|---|---|
| `src/ttemu/world.py` | The simulated health system: patients, visits, a measured marker, treatment decisions, loss to follow-up, MACE, competing deaths, a negative-control admission; true risks under any strategy |
| `src/ttemu/learners.py` | Penalised logistic learners (Newton with step-halving) and a cross-fitted convex ensemble |
| `src/ttemu/estimators.py` | Clone-censor bookkeeping, weights, the weighted Aalen–Johansen estimator, sequential regression, longitudinal TMLE and its influence curve |
| `src/ttemu/study.py` | One replicate: every estimator on one simulated cohort |
| `experiments/` | `run_study.py` (the full study), `summarize.py`, `export_demo.py`, `make_figures.py`, `build_paper.py`, `build_site.py`, `build_pdf.py`, `smoke_test.py` |
| `results/` | Raw replicate tables, summary tables, true risks and the data behind the interactive page |
| `paper/` | The paper template and the generated paper |
| `site/`, `docs/` | Templates and the built GitHub Pages site |
| `tests/` | Unit tests: cohort bookkeeping, strategy simulation, learners, weights, influence curves, solver stability |

## Reproduce

```bash
python -m pip install -e ".[test,site]"
pytest
python experiments/smoke_test.py               # one small replicate end to end, about a minute
python experiments/run_study.py --workers 8    # the full study (several hours)
python experiments/summarize.py
python experiments/export_demo.py --workers 8
python experiments/make_figures.py
python experiments/build_paper.py
python experiments/build_site.py               # needs Edge or Chrome for the PDF; --no-pdf skips it
```

<!-- runtime:start -->The full study (1,000 simulated cohorts, each analysed with five estimators, 50 bootstrap resamples for the three simpler ones, and a negative-control analysis) took 3.6 hours on 11 worker processes, not counting 11.8 hours when the machine was suspended (results/run_meta.json records how that was measured).<!-- runtime:end -->

Any single cohort can be regenerated and analysed on its own:

```python
from ttemu.study import run_replicate, truth_for
truth = truth_for("base", n=200_000)
out = run_replicate("base", rep=0, truth=truth)
```

## Scope

Every patient, visit, treatment and outcome is simulated. The cohort is loosely modelled on glycaemic control in type 2 diabetes, but every coefficient is a simulation parameter, not an estimate of any real drug's effect: the results describe the methods, not a treatment.

## Licence and citation

Code: MIT. Text and figures: CC BY 4.0. See `CITATION.cff` or `CITATION.bib`.
