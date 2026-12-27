"""Build the GitHub Pages site in docs/ from the study's outputs.

    python experiments/build_site.py            # site and docs/paper.pdf
    python experiments/build_site.py --no-pdf   # site only

Reads results/ (run_study.py, summarize.py and export_demo.py write it), figures/ (make_figures.py),
paper/paper.md and the templates in site/, and writes docs/. Every number on the overview and brief
pages is filled in from results/, so they cannot drift from the study. Requires the optional
``markdown`` package (``pip install -e ".[site]"``). The PDF is printed by experiments/build_pdf.py
with Edge or Chrome.
"""
from __future__ import annotations

import html
import json
import math
import re
import shutil
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
SITE = ROOT / "site"
NAME = "target-trial-emulation"
BASE_URL = f"https://aderovick.github.io/{NAME}/"
REPO_URL = f"https://github.com/AderoVick/{NAME}"
PAPER_DESCRIPTION = (
    "A target trial simulation tests five ways to estimate treatment effects from routine health "
    "records when risk factors and treatment decisions change over time."
)
PAPER_TITLE = ("Emulating the trial that was never run: targeted learning for treatment strategies in "
               "routine health records")
PAPER_DOI = "10.5281/zenodo.25655797"
DATE_ISO, DATE_TEXT = "2026-12-25", "25 December 2026"
sys.path.insert(0, str(ROOT / "src"))

from ttemu.estimators import ESTIMATORS, G_MIN, PROPOSED  # noqa: E402
from ttemu.world import K, SCENARIOS, THETAS  # noqa: E402

MINUS = "\u2212"
EST_SHORT = {
    "unadjusted": "Per-protocol, unweighted",
    "ipw": "Inverse probability weighting",
    "ice": "G-computation (sequential regression)",
    "tmle": "TMLE, main-term models",
    "tmle_sl": "Proposed: cross-fitted TMLE with an ensemble",
}
SCEN_SHORT = {"base": "Base", "nonlinear": "Nonlinear", "strict": "Strict guideline", "hidden": "Hidden frailty",
              "small": "Small cohort"}
TARGETS = ("r70", "r80", "rd")


def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x: float, digits: int = 1) -> str:
    return "–" if _bad(x) else f"{x:.{digits}f}".replace("-", MINUS)


def signed(x: float, digits: int = 1) -> str:
    if _bad(x):
        return "–"
    s = f"{x:+.{digits}f}"
    return s.replace("-", MINUS) if float(s) != 0 else s[1:]


def pct(p: float, digits: int = 1) -> str:
    """A probability as a percentage: 8.2%."""
    return "–" if _bad(p) else num(100 * p, digits) + "%"


def pts(d: float, digits: int = 2) -> str:
    """A difference of probabilities in percentage points, signed: −1.59."""
    return "–" if _bad(d) else signed(100 * d, digits)


def big(x: float) -> str:
    return "–" if _bad(x) else f"{x:,.0f}".replace("-", MINUS)


def fill(template: str, values: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key not in values:
            raise KeyError(f"template placeholder {{{{{key}}}}} has no value")
        return str(values[key])

    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def protect_math(text: str):
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"@@MATH{len(store) - 1}@@"

    text = re.sub(r"\$\$.+?\$\$", keep, text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$", keep, text)
    return text, store


def restore_math(text: str, store) -> str:
    def put(m):
        s = store[int(m.group(1))]
        if s.startswith("$$"):
            return "\\[" + html.escape(s[2:-2], quote=False) + "\\]"
        return "\\(" + html.escape(s[1:-1], quote=False) + "\\)"

    return re.sub(r"@@MATH(\d+)@@", put, text)


def render_paper() -> str:
    import markdown

    src = (ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    src = re.sub(r"\A---\n.*?\n---\n", "", src, flags=re.S)
    src = re.sub(r"\A<!--.*?-->\n", "", src, flags=re.S)
    src = src.replace("](../figures/", "](figures/")
    body, store = protect_math(src)
    out = markdown.markdown(body, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    out = restore_math(out, store)
    # keep each figure and its caption together
    out = re.sub(r'<p>(<img [^>]*>)</p>\s*<p><em>(Figure [^<]*)</em></p>',
                 r'<figure class="paper-figure">\1<figcaption>\2</figcaption></figure>', out)
    return out


def load():
    se = pd.read_csv(RESULTS / "summary_estimators.csv")
    sn = pd.read_csv(RESULTS / "summary_nco.csv")
    sd = pd.read_csv(RESULTS / "summary_diag.csv", float_precision="round_trip")
    key = json.loads((RESULTS / "key_numbers.json").read_text(encoding="utf-8"))
    truth = json.loads((RESULTS / "truth.json").read_text(encoding="utf-8"))
    demo = json.loads((RESULTS / "demo.json").read_text(encoding="utf-8"))
    return se, sn, sd, key, truth, demo


def scenarios_in(df) -> list[str]:
    return [s for s in SCENARIOS if s in set(df.scenario)]


def main_table(se: pd.DataFrame) -> str:
    """Bias and coverage of the risk difference, estimator by scenario."""
    scen = scenarios_in(se)
    q = se[se.target == "rd"].set_index(["scenario", "estimator"])
    rows = []
    for e in ESTIMATORS:
        cls = ' class="hl"' if e == PROPOSED else ""
        cells = []
        for s in scen:
            r = q.loc[(s, e)]
            low = ' lowcov' if r.coverage < 90 else ""
            cells.append(f'<td class="num">{pts(r.bias)}</td><td class="num{low}">{num(r.coverage, 1)}%</td>')
        rows.append(f'<tr{cls}><th scope="row">{html.escape(EST_SHORT[e])}</th>' + "".join(cells) + "</tr>")
    head1 = "".join(f'<th colspan="2" class="num" style="text-align:center">{SCEN_SHORT[s]}<br>'
                    f'<span style="font-weight:400">truth {pts(q.loc[(s, ESTIMATORS[0])].truth)}</span></th>'
                    for s in scen)
    head2 = '<th class="num">Bias</th><th class="num">Coverage</th>' * len(scen)
    return ('<div class="table-scroll"><table class="results"><thead><tr><th rowspan="2">Estimator</th>' + head1
            + "</tr><tr>" + head2 + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            '<p class="sans" style="color:var(--ink-2);font-size:.84rem">Difference in three-year MACE risk, '
            "intensify at 7.0% minus intensify at 8.0%, in percentage points. Bias: mean estimate minus the true "
            "difference over the simulated cohorts. Coverage: share of 95% intervals that contained the true "
            f"difference (in red when below 90%). Monte Carlo standard errors are in the paper.</p>")


def diag_table(sn: pd.DataFrame, sd: pd.DataFrame) -> str:
    scen = scenarios_in(sn)
    n = sn.set_index("scenario")
    d = sd.set_index("scenario")
    rows = []
    for s in scen:
        rows.append(f'<tr><th scope="row">{SCEN_SHORT[s]}</th>'
                    f'<td class="num">{num(n.loc[s, "fire"], 1)}%</td>'
                    f'<td class="num">{pts(n.loc[s, "mean_estimate"])}</td>'
                    f'<td class="num">{pct(d.loc[s, "follow_70"], 0)} / {pct(d.loc[s, "follow_80"], 0)}</td>'
                    f'<td class="num">{num(d.loc[s, f"{PROPOSED}_wmax_70"], 0)} / {num(d.loc[s, f"{PROPOSED}_wmax_80"], 0)}</td>'
                    "</tr>")
    return ('<div class="table-scroll"><table><thead><tr><th>Scenario</th>'
            '<th class="num">Negative control fires</th><th class="num">Mean negative-control difference</th>'
            '<th class="num">Still following at three years (7.0 / 8.0)</th>'
            '<th class="num">Mean largest weight (7.0 / 8.0)</th></tr></thead><tbody>' + "".join(rows)
            + "</tbody></table></div>"
            '<p class="sans" style="color:var(--ink-2);font-size:.84rem">The negative-control check applies the '
            "proposed estimator to an admission that intensification cannot cause and counts how often its 95% "
            "interval excludes zero. Followers: share of patients still at risk and following each strategy at the "
            f"start of the last quarter. Weights are capped at {1 / G_MIN:.0f}.</p>")


def site_values() -> dict:
    se, sn, sd, key, truth, demo = load()
    reps = key["reps"]
    v = {"paper_doi": PAPER_DOI, "base_url": BASE_URL, "repo_url": REPO_URL, "paper_title": PAPER_TITLE, "date_iso": DATE_ISO,
         "date_slash": DATE_ISO.replace("-", "/"), "date_text": DATE_TEXT,
         "table_main": main_table(se), "table_diag": diag_table(sn, sd),
         "replicates_total": f"{key['replicates']:,}", "boot": key["boot"], "truth_n": big(key["truth_n"]),
         "minutes": key["minutes"], "hours": num(key["minutes"] / 60, 1), "workers": key["workers"],
         "hours_suspended": num(key.get("minutes_suspended", 0) / 60, 1),
         "secs_per_rep": num(key["seconds_per_replicate"], 0), "g_min": f"{G_MIN:g}", "w_max": f"{1 / G_MIN:.0f}",
         "K": K, "years": K // 4, "n_base": big(SCENARIOS["base"].n), "n_small": big(SCENARIOS["small"].n),
         "theta_lo": f"{THETAS[0]:.1f}", "theta_hi": f"{THETAS[1]:.1f}", "n_scen": len(reps)}
    for s, r in reps.items():
        v[f"reps_{s}"] = r
    # estimator performance: b_tmle_sl_rd_base, cov_ipw_r70_strict, ...
    for r in se.itertuples():
        sfx = f"_{r.estimator}_{r.target}_{r.scenario}"
        rd = r.target == "rd"
        v["est" + sfx] = pts(r.mean_estimate) if rd else pct(r.mean_estimate, 2)
        v["b" + sfx] = pts(r.bias)
        v["babs" + sfx] = num(abs(100 * r.bias), 2)
        v["bse" + sfx] = num(100 * r.bias_se, 2)
        v["esd" + sfx] = num(100 * r.emp_se, 2)
        v["msd" + sfx] = num(100 * r.model_se, 2)
        v["ser" + sfx] = num(r.se_ratio, 2)
        v["rmse" + sfx] = num(100 * r.rmse, 2)
        v["cov" + sfx] = f"{num(r.coverage, 1)}%"
        v["cov0" + sfx] = f"{num(r.coverage, 0)}%"
        v["covse" + sfx] = num(r.coverage_se, 1)
        v["wid" + sfx] = num(100 * r.width, 2)
        v["pow" + sfx] = f"{num(r.excl0, 0)}%"
        v["sec" + sfx] = num(r.seconds, 1)
        v["relb" + sfx] = f"{num(abs(100 * r.bias / r.truth), 0)}%"
    for s, t in truth["truth"].items():
        v[f"tr_r70_{s}"], v[f"tr_r80_{s}"] = pct(t["r70"], 2), pct(t["r80"], 2)
        v[f"tr_rd_{s}"], v[f"trabs_rd_{s}"] = pts(t["rd"]), num(abs(100 * t["rd"]), 2)
        v[f"natural_{s}"] = pct(t["natural"], 2)
        v[f"nco_tr_{s}"] = pts(t["nco_rd"])
    for r in sn.itertuples():
        v[f"nco_fire_{r.scenario}"] = f"{num(r.fire, 1)}%"
        v[f"nco_firese_{r.scenario}"] = num(r.fire_se, 1)
        v[f"nco_m_{r.scenario}"] = pts(r.mean_estimate)
        v[f"nco_esd_{r.scenario}"] = num(100 * r.emp_se, 2)
        v[f"nco_corr_{r.scenario}"] = num(r.corr_err, 2)
    for r in sd.itertuples():
        s = r.scenario
        v[f"mace_{s}"], v[f"lost_{s}"], v[f"treated_{s}"] = pct(r.mace), pct(r.lost), pct(r.treated, 0)
        for t in ("70", "80"):
            v[f"follow{t}_{s}"] = pct(getattr(r, f"follow_{t}"), 0)
            v[f"wmax{t}_{s}"] = num(getattr(r, f"{PROPOSED}_wmax_{t}"), 0)
            v[f"wmaxmax{t}_{s}"] = num(getattr(r, f"{PROPOSED}_wmax_{t}_max"), 0)
            v[f"atcap{t}_{s}"] = pct(getattr(r, f"{PROPOSED}_wmax_{t}_atcap"), 1)
            v[f"trunc{t}_{s}"] = f"{num(100 * getattr(r, f'{PROPOSED}_trunc_{t}'), 2)}%"
    # the demo's sample and the risk curve
    c = demo["curve"]
    v["demo_n"] = big(demo["n"])
    v["curve_lo"], v["curve_hi"] = f"{c['theta'][0]:.1f}", f"{c['theta'][-1]:.1f}"
    v["never_base"] = pct(c["never"], 2)
    v["curve_span"] = num(100 * (c["truth"][-1] - c["truth"][0]), 2)
    v["follow_lo"], v["follow_hi"] = pct(min(c["follow"]), 0), pct(max(c["follow"]), 0)
    v["wmax_lo"] = num(min(c["wmax"]), 0)
    capped = [t for t, w in zip(c["theta"], c["wmax"]) if w >= (1 - 1e-9) / G_MIN]
    v["cap_from"] = f"{min(capped):g}" if capped else "–"
    # headline tiles
    v["tile_1"] = v[f"b_unadjusted_rd_base"]
    v["tile_1_text"] = ("base scenario bias of the unweighted estimate in percentage points (true difference "
                        f"{v['tr_rd_base']})")
    v["tile_2"] = v[f"cov_{PROPOSED}_rd_base"]
    v["tile_2_text"] = "coverage of the proposed estimator’s 95% intervals in the base scenario"
    v["tile_3"] = v["nco_fire_hidden"]
    v["tile_3_text"] = "of cohorts with hidden confounding flagged by the negative-control check"
    v["og_description"] = (f"Five methods compared across {v['replicates_total']} simulated cohorts. "
                           f"The true risk difference was {v['tr_rd_nonlinear']} percentage points in the "
                           f"nonlinear scenario and {v['tr_rd_base']} in the other four.")
    return v


def model_json(se: pd.DataFrame, sn: pd.DataFrame, sd: pd.DataFrame, key: dict) -> dict:
    def clean(df, cols):
        out = []
        for _, r in df.iterrows():
            out.append({c: (r[c] if isinstance(r[c], str) else (None if not np.isfinite(r[c]) else round(float(r[c]), 6)))
                        for c in cols})
        return out

    return {"scenarios": {k: s.label for k, s in SCENARIOS.items() if k in key["reps"]}, "short": SCEN_SHORT,
            "estimators": EST_SHORT, "proposed": PROPOSED, "reps": key["reps"],
            "est": clean(se, ["scenario", "estimator", "target", "truth", "mean_estimate", "bias", "bias_se", "emp_se",
                              "model_se", "se_ratio", "rmse", "coverage", "coverage_se", "width", "excl0"]),
            "nco": clean(sn, ["scenario", "truth", "mean_estimate", "emp_se", "fire", "fire_se"]),
            "diag": clean(sd, ["scenario", "mace", "lost", "treated", "follow_70", "follow_80",
                               f"{PROPOSED}_wmax_70", f"{PROPOSED}_wmax_80"])}


def write_zip() -> None:
    with ZipFile(DOCS / "source.zip", "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for folder in ("paper", "experiments", "results", "site", "figures", "src", "tests"):
            for f in sorted((ROOT / folder).rglob("*")):
                if (f.is_file() and not set(f.parts) & {"__pycache__", ".pytest_cache"} and ".partial." not in f.name
                        and f.suffix in {".py", ".txt", ".html", ".js", ".css", ".png", ".md", ".json", ".gz", ".csv"}):
                    z.write(f, f"{NAME}/" + f.relative_to(ROOT).as_posix())
        for name in ("pyproject.toml", "LICENSE", "README.md", "CITATION.cff", "CITATION.bib", "project.json"):
            z.write(ROOT / name, f"{NAME}/" + name)


def main() -> None:
    draft = "--draft" in sys.argv     # for trial runs: build even if claims are still marked for checking
    values = site_values()
    for frag in sorted((SITE / "fragments").glob("*.html")):
        values[frag.stem + "_html"] = fill(frag.read_text(encoding="utf-8"), values)

    (DOCS / "assets").mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "figures", DOCS / "figures", dirs_exist_ok=True)
    for f in (SITE / "assets").iterdir():
        shutil.copy(f, DOCS / "assets" / f.name)
    shutil.copy(ROOT / "CITATION.bib", DOCS / "citation.bib")
    for name in ("summary_estimators.csv", "summary_nco.csv", "summary_diag.csv"):
        shutil.copy(RESULTS / name, DOCS / "assets" / name)
    se, sn, sd, key, _, _ = load()
    (DOCS / "assets" / "model.json").write_text(json.dumps(model_json(se, sn, sd, key), separators=(",", ":"),
                                                           allow_nan=False), encoding="utf-8")
    shutil.copy(RESULTS / "demo.json", DOCS / "assets" / "demo.json")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    def checked(page: str, name: str) -> None:
        marks = sorted(set(re.findall(r"\[\[CHECK[^\]]*\]\]", page)))
        if marks and not draft:
            raise SystemExit(f"{name}: claims still marked for checking: {', '.join(marks)}")

    for name in ("index", "brief"):
        page = fill((SITE / f"{name}.template.html").read_text(encoding="utf-8"), values)
        checked(page, f"site/{name}")
        if name == "index":
            # inline the data so that docs/index.html also works when opened from disk
            tags = []
            for element, source in (("tte-sample", "demo.json"), ("tte-study", "model.json")):
                data = (DOCS / "assets" / source).read_text(encoding="utf-8").replace("<", r"\u003c")
                tags.append(f'<script type="application/json" id="{element}">{data}</script>')
            page = page.replace('<script src="assets/demo.js">', "\n".join(tags) + '\n<script src="assets/demo.js">')
        (DOCS / f"{name}.html").write_text(page, encoding="utf-8", newline="\n")

    paper_html = render_paper()
    left = re.findall(r"\{\{\w+\}\}", paper_html)
    if left:
        raise SystemExit(f"paper/paper.md still has unfilled placeholders: {sorted(set(left))}")
    checked(paper_html, "paper/paper.md")
    values_paper = dict(values, paper_body=paper_html, paper_description=html.escape(PAPER_DESCRIPTION, quote=True))
    paper = fill((SITE / "paper.template.html").read_text(encoding="utf-8"), values_paper)
    (DOCS / "paper.html").write_text(paper, encoding="utf-8", newline="\n")
    write_zip()
    print("site written to", DOCS)
    if "--no-pdf" not in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from build_pdf import print_pdf

        print("PDF written to", print_pdf(DOCS / "paper.html", DOCS / "paper.pdf"))


if __name__ == "__main__":
    main()
