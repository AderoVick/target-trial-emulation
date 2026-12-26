"""Fill the paper's numbers from the study's outputs.

    python experiments/build_paper.py [--draft]

Reads paper/paper.template.md and results/ (summarize.py and export_demo.py write it) and writes
paper/paper.md, the version people read on GitHub and the one build_site.py turns into the web page
and PDF, and the key-results block of README.md. Every number comes through a named placeholder, the
same ones the site uses, so the paper cannot drift from the study. Edit the template, not paper.md.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_site import EST_SHORT, ROOT, SCEN_SHORT, fill, load, num, pct, pts, site_values  # noqa: E402

from ttemu.estimators import ESTIMATORS, PROPOSED  # noqa: E402
from ttemu.world import SCENARIOS  # noqa: E402

MD_NAME = dict(EST_SHORT, tmle_sl="**Proposed: cross-fitted TMLE with an ensemble**")
SCEN_TEXT = {
    "base": "Every confounder recorded; smooth (logistic) mechanisms",
    "nonlinear": "Threshold effects and interactions in treatment and outcome; main-term models misspecified",
    "strict": "Intensification nearly determined by the reading (α₀ = −0.4, α_M = 4.5)",
    "hidden": "Clinicians hold back intensification in frail patients; frailty unrecorded (α_U = −0.9)",
    "small": "Base mechanism, first 1,500 patients",
}


def _md_table(header, align, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def table_scenarios(key: dict, sd: pd.DataFrame, truth: dict) -> str:
    d = sd.set_index("scenario")
    rows = []
    for s in [s for s in SCENARIOS if s in key["reps"]]:
        t = truth["truth"][s]
        rows.append([SCEN_SHORT[s], SCEN_TEXT[s], f"{SCENARIOS[s].n:,}", str(key["reps"][s]), pts(t["rd"]),
                     pct(d.loc[s, "mace"]), pct(d.loc[s, "lost"]), pct(d.loc[s, "treated"], 0),
                     f"{pct(d.loc[s, 'follow_70'], 0)} / {pct(d.loc[s, 'follow_80'], 0)}"])
    return _md_table(["Scenario", "What changes", "Patients", "Cohorts", "True difference", "MACE", "Lost",
                      "Intensified", "Following at 3 years (7.0 / 8.0)"],
                     ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def table_rd(se: pd.DataFrame) -> str:
    q = se[se.target == "rd"].set_index(["scenario", "estimator"])
    rows = []
    for s in [s for s in SCENARIOS if s in set(se.scenario)]:
        rows.append([f"*{SCEN_SHORT[s]}: truth {pts(q.loc[(s, ESTIMATORS[0])].truth)}*", "", "", "", "", "", ""])
        for e in ESTIMATORS:
            r = q.loc[(s, e)]
            rows.append([MD_NAME[e], f"{pts(r.bias)} ({num(100 * r.bias_se, 2)})", num(100 * r.emp_se, 2),
                         num(r.se_ratio, 2), num(100 * r.rmse, 2), f"{num(r.coverage, 1)} ({num(r.coverage_se, 1)})",
                         f"{num(r.excl0, 0)}%"])
    return _md_table(["Estimator", "Bias (MC SE)", "Empirical SE", "SE ratio", "RMSE", "Coverage, % (MC SE)",
                      "Excludes 0"], ["---"] + ["---:"] * 6, rows)


def table_risk(se: pd.DataFrame) -> str:
    scen = [s for s in SCENARIOS if s in set(se.scenario)]
    q = se.set_index(["scenario", "estimator", "target"])
    rows = []
    for t, label in (("r70", "Intensify at 7.0"), ("r80", "Intensify at 8.0")):
        rows.append([f"*{label}*"] + [f"*truth {pct(q.loc[(s, ESTIMATORS[0], t)].truth, 2)}*" for s in scen])
        for e in ESTIMATORS:
            rows.append([MD_NAME[e]] + [f"{pts(q.loc[(s, e, t)].bias)} ({num(q.loc[(s, e, t)].coverage, 0)}%)"
                                        for s in scen])
    return _md_table(["Estimator"] + [SCEN_SHORT[s] for s in scen], ["---"] + ["---:"] * len(scen), rows)


def table_diag(sn: pd.DataFrame, sd: pd.DataFrame) -> str:
    n, d = sn.set_index("scenario"), sd.set_index("scenario")
    rows = []
    for s in [s for s in SCENARIOS if s in set(sn.scenario)]:
        p = PROPOSED
        rows.append([SCEN_SHORT[s], pts(n.loc[s, "truth"]), pts(n.loc[s, "mean_estimate"]),
                     num(100 * n.loc[s, "emp_se"], 2), f"{num(n.loc[s, 'fire'], 1)}% ({num(n.loc[s, 'fire_se'], 1)})",
                     f"{num(d.loc[s, f'{p}_wmax_70'], 0)} / {num(d.loc[s, f'{p}_wmax_80'], 0)}",
                     f"{num(d.loc[s, f'{p}_wmax_70_max'], 0)} / {num(d.loc[s, f'{p}_wmax_80_max'], 0)}",
                     f"{num(100 * d.loc[s, f'{p}_trunc_70'], 2)}% / {num(100 * d.loc[s, f'{p}_trunc_80'], 2)}%"])
    return _md_table(["Scenario", "Negative control: truth", "Mean estimate", "Empirical SE", "Fires (MC SE)",
                      "Mean largest weight (7.0 / 8.0)", "Largest weight in any cohort", "Person-quarters capped"],
                     ["---"] + ["---:"] * 7, rows)


def table_time(se: pd.DataFrame, key: dict) -> str:
    q = se[se.target == "rd"].set_index(["scenario", "estimator"])
    scen = [s for s in ("base", "small") if s in set(se.scenario)]
    rows = []
    for label, est in (("Per-protocol, IPW and g-computation, with bootstrap (each)", "ipw"),
                       ("TMLE, main-term models", "tmle"), ("Proposed: cross-fitted TMLE with an ensemble", PROPOSED)):
        rows.append([label] + [num(q.loc[(s, est)].seconds, 1) for s in scen])
    cap = (f"**Table 6.** Median seconds per cohort, both strategies, in one of {key['workers']} worker processes. The "
           f"first row splits the {key['boot']}-resample bootstrap equally among the three simpler estimators.")
    return cap + "\n\n" + _md_table(["Estimator"] + [f"{SCEN_SHORT[s]} ({SCENARIOS[s].n:,} patients)" for s in scen],
                                    ["---"] + ["---:"] * len(scen), rows)


def paper_values() -> dict:
    v = site_values()
    se, sn, sd, key, truth, _ = load()
    v.update({"table_scenarios_md": table_scenarios(key, sd, truth), "table_rd_md": table_rd(se),
              "table_risk_md": table_risk(se), "table_diag_md": table_diag(sn, sd), "table_time_md": table_time(se, key)})
    return v


README_RESULTS = """The table compares three-year cardiovascular event risk under two simulated strategies (intensify at 7.0% minus intensify at 8.0%). Each of the three scenarios shown has a true risk difference of {{tr_rd_base}} percentage points and {{reps_base}} simulated cohorts of {{n_base}} patients.

| Estimator | Base: bias (coverage) | Strict guideline | Hidden frailty |
|---|---:|---:|---:|
| Per-protocol, unweighted | {{b_unadjusted_rd_base}} ({{cov_unadjusted_rd_base}}) | {{b_unadjusted_rd_strict}} ({{cov_unadjusted_rd_strict}}) | {{b_unadjusted_rd_hidden}} ({{cov_unadjusted_rd_hidden}}) |
| Inverse probability weighting | {{b_ipw_rd_base}} ({{cov_ipw_rd_base}}) | {{b_ipw_rd_strict}} ({{cov_ipw_rd_strict}}) | {{b_ipw_rd_hidden}} ({{cov_ipw_rd_hidden}}) |
| G-computation (sequential regression) | {{b_ice_rd_base}} ({{cov_ice_rd_base}}) | {{b_ice_rd_strict}} ({{cov_ice_rd_strict}}) | {{b_ice_rd_hidden}} ({{cov_ice_rd_hidden}}) |
| TMLE, main-term models | {{b_tmle_rd_base}} ({{cov_tmle_rd_base}}) | {{b_tmle_rd_strict}} ({{cov_tmle_rd_strict}}) | {{b_tmle_rd_hidden}} ({{cov_tmle_rd_hidden}}) |
| **Proposed: cross-fitted TMLE with an ensemble** | **{{b_tmle_sl_rd_base}} ({{cov_tmle_sl_rd_base}})** | **{{b_tmle_sl_rd_strict}} ({{cov_tmle_sl_rd_strict}})** | **{{b_tmle_sl_rd_hidden}} ({{cov_tmle_sl_rd_hidden}})** |

Bias in percentage points; coverage of nominal 95% intervals in parentheses.

* **Negative-control check.** Applied to an admission that intensification cannot cause, the proposed estimator's 95% interval excluded zero in {{nco_fire_hidden}} of hidden-frailty cohorts and {{nco_fire_base}} of base cohorts.
* **Positivity.** Under the strict guideline the largest weight for the 8.0 strategy reached its cap of {{w_max}} in {{atcap80_strict}} of cohorts (base: {{atcap80_base}}). The weighted and targeted estimates stayed nearly unbiased, but their spread rose by about a third and their intervals for the 8.0 strategy's risk covered {{cov_ipw_r80_strict}} (weighting) and {{cov_tmle_sl_r80_strict}} (proposed).
* **Misspecified models.** With threshold effects and interactions that main-term models miss, main-term TMLE was biased by {{b_tmle_rd_nonlinear}} points against a true {{tr_rd_nonlinear}}; the proposed estimator's cross-fitted ensembles halved that, to {{b_tmle_sl_rd_nonlinear}}.
* **Small cohorts** ({{n_small}} patients) and the risks under each strategy are in the paper (Tables 3 to 5)."""

README_RUNTIME = ("The full study ({{replicates_total}} simulated cohorts, each analysed with five estimators, "
                  "{{boot}} bootstrap resamples for the three simpler ones, and a negative-control analysis) took "
                  "{{hours}} hours on {{workers}} worker processes, not counting {{hours_suspended}} hours when the "
                  "machine was suspended (results/run_meta.json records how that was measured).")


def fill_readme(values: dict) -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    for name, block in (("key-results", README_RESULTS), ("runtime", README_RUNTIME)):
        body = fill(block, values)
        sep = "\n" if name == "key-results" else ""
        pattern = re.compile(rf"(<!-- {name}:start -->).*?(<!-- {name}:end -->)", re.S)
        if not pattern.search(text):
            raise SystemExit(f"README.md is missing the {name} markers")
        text = pattern.sub(lambda m: m.group(1) + sep + body + sep + m.group(2), text, count=1)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    src = (ROOT / "paper" / "paper.template.md").read_text(encoding="utf-8")
    values = paper_values()
    fill_readme(values)
    out = fill(src, values)
    left = re.findall(r"\{\{\w+\}\}|@@\w+@@|\[\[CHECK[^\]]*\]\]", out)
    if left and "--draft" not in sys.argv:
        raise SystemExit(f"unfilled placeholders or unchecked claims: {sorted(set(left))}")
    banner = ("<!-- Generated by experiments/build_paper.py from paper/paper.template.md and results/. "
              "Edit the template, not this file. -->\n")
    out = re.sub(r"\A(---\n.*?\n---\n)", lambda m: m.group(1) + banner, out, flags=re.S)
    (ROOT / "paper" / "paper.md").write_text(out, encoding="utf-8", newline="\n")
    print("paper/paper.md written,", len(out.split()), "words", "(draft: markers left)" if left else "")


if __name__ == "__main__":
    main()
