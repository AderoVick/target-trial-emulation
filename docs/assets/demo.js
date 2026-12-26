/* Interactive analysis for "Emulating the trial that was never run".
 *
 * Holds one simulated cohort (results/demo.json, written by experiments/export_demo.py): for every
 * patient and quarter, the measured marker (in hundredths, truncated), the recorded treatment, the
 * outcome, and the fitted probabilities of intensification (at decision points) and of loss to
 * follow-up (in ten-thousandths). For any threshold theta the page
 *   1. follows each patient under "intensify at the first visit with a marker of at least theta",
 *   2. censors the patient's clone at the first quarter whose recorded treatment differs,
 *   3. weights each remaining clone by 1 / max(P(followed and stayed in care so far), g_min),
 *   4. computes the Aalen-Johansen risk of MACE by the end of quarter 12, treating death as a
 *      competing event, with and without the weights.
 * This is exactly ttemu.estimators.aalen_johansen with ttemu.estimators.weights(cum_g(...)), and the
 * page checks its numbers against the package's at the study's two thresholds.
 */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const SVGNS = "http://www.w3.org/2000/svg";
  const MINUS = "\u2212";
  const fmt = (x, d = 1) => (x == null || !Number.isFinite(x)) ? "–" : x.toFixed(d).replace("-", MINUS);
  const pct = (p, d = 2) => (p == null || !Number.isFinite(p)) ? "–" : fmt(100 * p, d) + "%";
  const pts = (x, d = 2) => {
    if (x == null || !Number.isFinite(x)) return "–";
    const s = (100 * x).toFixed(d);
    return (parseFloat(s) > 0 ? "+" : "") + s.replace("-", MINUS);
  };
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function el(tag, attrs = {}, parent = null, text = null) {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  async function load(id, url) {
    const tag = $(id);
    if (tag) return JSON.parse(tag.textContent);
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    return r.json();
  }

  /* ---------------------------------------------------------------- the cohort and the estimator */

  let C = null;   // decoded cohort

  function decode(demo) {
    const s = demo.sample;
    return { n: s.L.length, K: demo.K, gmin: demo.g_min, L: s.L, st: s.s, a: s.a, m: s.m, pa: s.pa, pc: s.pc };
  }

  /** Clone, censor and weight every patient for threshold T (hundredths); return both risks. */
  function analyse(T) {
    const { n, K, gmin } = C;
    const wT = new Float64Array(K), wE = new Float64Array(K), wF = new Float64Array(K);
    const uT = new Float64Array(K), uE = new Float64Array(K), uF = new Float64Array(K);
    let followEnd = 0, wmax = 0;
    for (let i = 0; i < n; i++) {
      const L = C.L[i], st = C.st[i], a = C.a[i], m = C.m[i], pa = C.pa[i], pc = C.pc[i];
      let d = false, cg = 1;
      for (let k = 0; k <= L; k++) {
        const visit = m[k] !== null;
        if (visit && m[k] >= T) d = true;                 // the strategy's treatment this quarter
        const treated = a >= 0 && a <= k;                 // the recorded treatment
        if (treated !== d) break;                         // deviates: the clone is censored here
        if (visit && !(a >= 0 && a < k)) {                // a decision point: visit, not yet treated
          const p = pa[k] / 1e4;
          cg *= d ? p : 1 - p;
        }
        cg *= 1 - pc[k] / 1e4;                            // stayed in care this quarter
        if (k === K - 1) followEnd++;
        if (k === L && st === 3) break;                   // lost to follow-up this quarter
        const w = 1 / Math.max(cg, gmin);
        if (w > wmax) wmax = w;
        wT[k] += w; uT[k] += 1;
        if (k === L && st === 1) { wE[k] += w; uE[k] += 1; }
        if (k === L && st === 2) { wF[k] += w; uF[k] += 1; }
      }
    }
    const aj = (T_, E_, F_) => {
      let surv = 1, risk = 0;
      for (let k = 0; k < K; k++) {
        if (T_[k] <= 0) break;
        const he = E_[k] / T_[k], hf = F_[k] / T_[k];
        risk += surv * he;
        surv *= 1 - he - hf;
      }
      return risk;
    };
    return { ipw: aj(wT, wE, wF), unadj: aj(uT, uE, uF), follow: followEnd / n, wmax };
  }

  /** One patient's two clones: status, weight and the reason for any censoring, quarter by quarter. */
  function clone(i, T) {
    const { K, gmin } = C;
    const L = C.L[i], st = C.st[i], a = C.a[i], m = C.m[i], pa = C.pa[i], pc = C.pc[i];
    const out = [];
    let d = false, cg = 1, end = null;
    for (let k = 0; k <= L; k++) {
      const visit = m[k] !== null;
      const trig = visit && m[k] >= T && !d;
      if (visit && m[k] >= T) d = true;
      const treated = a >= 0 && a <= k;
      if (treated !== d) {
        end = { k, why: treated ? "intensified before any measured marker reached the threshold"
                                : `not intensified at a visit with a marker of ${fmt(m[k] / 100, 2)}%`
                                  + (trig ? "" : " (the strategy had already called for it)") };
        break;
      }
      if (visit && !(a >= 0 && a < k)) cg *= d ? pa[k] / 1e4 : 1 - pa[k] / 1e4;
      cg *= 1 - pc[k] / 1e4;
      if (k === L && st === 3) { end = { k, why: "lost to follow-up", lost: true }; break; }
      out.push({ k, w: 1 / Math.max(cg, gmin) });
      if (k === L && st === 1) end = { k, event: "MACE" };
      if (k === L && st === 2) end = { k, event: "death from another cause" };
    }
    if (!end) end = { k: K - 1, done: true };
    return { rows: out, end };
  }

  /* --------------------------------------------------------------------------- tool 1: the curve */

  const GRID = [];   // thresholds in hundredths, 6.50 to 9.50 by 0.05
  let CURVE = null;

  function truthAt(curve, theta) {
    const th = curve.theta, tr = curve.truth;
    if (theta <= th[0]) return { v: tr[0], exact: Math.abs(theta - th[0]) < 1e-9 };
    for (let j = 1; j < th.length; j++) {
      if (theta <= th[j] + 1e-9) {
        const f = (theta - th[j - 1]) / (th[j] - th[j - 1]);
        return { v: tr[j - 1] + f * (tr[j] - tr[j - 1]), exact: Math.abs(f) < 1e-9 || Math.abs(f - 1) < 1e-9 };
      }
    }
    return { v: tr[tr.length - 1], exact: false };
  }

  function drawCurve(demo, T) {
    const svg = $("cv-chart");
    svg.textContent = "";
    const W = 960, H = 420, ml = 62, mr = 18, mt = 16, mb = 48;
    const c = demo.curve;
    const x0 = 6.5, x1 = 9.5;
    const ys = [...c.truth, c.natural, ...CURVE.map((r) => r.ipw), ...CURVE.map((r) => r.unadj)];
    let y0 = Math.min(...ys), y1 = Math.max(...ys);
    const pad = (y1 - y0) * 0.08;
    y0 = Math.max(0, Math.floor((y0 - pad) * 200) / 200);
    y1 = Math.ceil((y1 + pad) * 200) / 200;
    const X = (t) => ml + (t - x0) / (x1 - x0) * (W - ml - mr);
    const Y = (v) => mt + (1 - (v - y0) / (y1 - y0)) * (H - mt - mb);
    const g = el("g", { class: "cv" }, svg);
    for (let v = Math.ceil(y0 * 200) / 200; v <= y1 + 1e-9; v += 0.005) {
      el("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), class: "grid" }, g);
      el("text", { x: ml - 8, y: Y(v) + 4, class: "tick", "text-anchor": "end" }, g, fmt(100 * v, 1) + "%");
    }
    for (let t = 6.5; t <= 9.5 + 1e-9; t += 0.5) {
      el("text", { x: X(t), y: H - mb + 18, class: "tick", "text-anchor": "middle" }, g, fmt(t, 1));
    }
    el("text", { x: (ml + W - mr) / 2, y: H - 6, class: "axis", "text-anchor": "middle" }, g,
       "θ: intensify at the first visit with a measured marker of at least θ (%)");
    for (const t of demo.thetas) el("line", { x1: X(t), x2: X(t), y1: mt, y2: H - mb, class: "strat" }, g);
    el("line", { x1: ml, x2: W - mr, y1: Y(c.natural), y2: Y(c.natural), class: "nat" }, g);
    el("text", { x: W - mr - 4, y: Y(c.natural) - 6, class: "lab", "text-anchor": "end" }, g, "clinicians decide");
    const path = (pts_) => "M" + pts_.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join("L");
    el("path", { d: path(CURVE.map((r) => [X(r.theta), Y(r.unadj)])), class: "unadj" }, g);
    el("path", { d: path(CURVE.map((r) => [X(r.theta), Y(r.ipw)])), class: "ipw" }, g);
    el("path", { d: path(c.theta.map((t, j) => [X(t), Y(c.truth[j])])), class: "truth" }, g);
    c.theta.forEach((t, j) => el("circle", { cx: X(t), cy: Y(c.truth[j]), r: 3, class: "truth-pt" }, g));
    const cur = CURVE[GRID.indexOf(T)];
    const th = T / 100;
    el("line", { x1: X(th), x2: X(th), y1: mt, y2: H - mb, class: "hair" }, g);
    const tv = truthAt(c, th);
    el("circle", { cx: X(th), cy: Y(tv.v), r: 6, class: "truth-now" }, g);
    el("circle", { cx: X(th), cy: Y(cur.unadj), r: 6, class: "unadj-now" }, g);
    el("circle", { cx: X(th), cy: Y(cur.ipw), r: 6, class: "ipw-now" }, g);
    // hover: the nearest threshold on the 0.05 grid
    const tip = $("cv-tip");
    const hit = el("rect", { x: ml, y: mt, width: W - ml - mr, height: H - mt - mb, class: "hit" }, g);
    const hair2 = el("line", { y1: mt, y2: H - mb, class: "hair2", visibility: "hidden" }, g);
    const move = (ev) => {
      const box = svg.getBoundingClientRect();
      const sx = (ev.clientX - box.left) * W / box.width;
      const t = Math.min(x1, Math.max(x0, x0 + (sx - ml) / (W - ml - mr) * (x1 - x0)));
      const j = Math.round((t - x0) / 0.05);
      const r = CURVE[Math.max(0, Math.min(CURVE.length - 1, j))];
      const tr = truthAt(c, r.theta);
      hair2.setAttribute("x1", X(r.theta)); hair2.setAttribute("x2", X(r.theta)); hair2.setAttribute("visibility", "visible");
      tip.innerHTML = `θ = <b>${fmt(r.theta, 2)}%</b><br>truth <b>${pct(tr.v)}</b>${tr.exact ? "" : " (interpolated)"}`
        + `<br>weighted <b>${pct(r.ipw)}</b><br>unweighted <b>${pct(r.unadj)}</b><br>following at 3 years ${pct(r.follow, 0)}`;
      const px = (X(r.theta) / W) * box.width, py = (ev.clientY - box.top);
      tip.style.left = `${Math.min(px + 14, box.width - 190)}px`;
      tip.style.top = `${Math.max(0, py - 30)}px`;
      tip.classList.add("on");
    };
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerleave", () => { tip.classList.remove("on"); hair2.setAttribute("visibility", "hidden"); });
  }

  function updateCurve(demo) {
    const theta = parseFloat($("cv-theta").value);
    const T = Math.round(theta * 100);
    $("cv-theta-out").textContent = fmt(theta, 2) + "%";
    const r = CURVE[GRID.indexOf(T)];
    const tv = truthAt(demo.curve, theta);
    $("cv-stats").innerHTML =
      `<div class="stat"><strong>${pct(tv.v)}</strong><span>true risk${tv.exact ? "" : " (interpolated between simulated thresholds)"}</span></div>`
      + `<div class="stat hl"><strong>${pct(r.ipw)}</strong><span>weighted estimate (${pts(r.ipw - tv.v)} points from the truth)</span></div>`
      + `<div class="stat"><strong>${pct(r.unadj)}</strong><span>unweighted per-protocol (${pts(r.unadj - tv.v)} points)</span></div>`
      + `<div class="stat"><strong>${pct(r.follow, 0)}</strong><span>of patients still following at the last quarter; largest weight ${fmt(r.wmax, 0)}</span></div>`;
    drawCurve(demo, T);
  }

  function checkLine(demo) {
    const parts = [];
    let worst = 0;
    for (const t of demo.thetas) {
      const mine = analyse(Math.round(t * 100));
      const ref = demo.check[t.toFixed(1)];
      worst = Math.max(worst, Math.abs(mine.ipw - ref.ipw), Math.abs(mine.unadj - ref.unadjusted));
      parts.push(`θ = ${fmt(t, 1)}: weighted ${pct(mine.ipw, 3)} (package ${pct(ref.ipw, 3)}; study, before rounding, ${pct(ref.study_ipw, 3)})`);
    }
    const ok = worst < 1e-9;
    const note = $("cv-check");
    note.className = "note " + (ok ? "check-ok" : "check-bad");
    note.textContent = (ok ? "✓ Your browser matches the Python package on the same numbers. " : "✗ Your browser and the Python package disagree. ")
      + parts.join("; ") + `. Largest difference ${worst.toExponential(1)}. Truth from ${demo.curve.truth_n.toLocaleString("en")} simulated patients per strategy.`;
  }

  /* ---------------------------------------------------------------------- tool 2: one patient */

  function drawPatient(demo, i) {
    const svg = $("pt-chart");
    svg.textContent = "";
    const K = C.K, L = C.L[i], st = C.st[i], a = C.a[i], m = C.m[i];
    const W = 960, ml = 168, mr = 16;
    const colW = (W - ml - mr) / K;
    const X = (k) => ml + (k + 0.5) * colW;
    const [tLo, tHi] = demo.thetas;
    const vals = m.filter((v) => v !== null).map((v) => v / 100);
    const y0 = Math.min(6.0, ...vals) - 0.2, y1 = Math.max(9.5, ...vals) + 0.2;
    const top = 18, bot = 150;
    const Y = (v) => top + (1 - (v - y0) / (y1 - y0)) * (bot - top);
    const g = el("g", { class: "pt" }, svg);
    for (let k = 0; k < K; k++) {
      el("rect", { x: ml + k * colW, y: top - 8, width: colW, height: 372, class: k % 2 ? "band" : "band2" }, g);
      el("text", { x: X(k), y: 392, class: "tick", "text-anchor": "middle" }, g, `Q${k + 1}`);
    }
    el("text", { x: 8, y: Y((tLo + tHi) / 2), class: "rowlab" }, g, "Measured marker");
    for (const t of [tLo, tHi]) {
      el("line", { x1: ml, x2: W - mr, y1: Y(t), y2: Y(t), class: t === tLo ? "thr lo" : "thr hi" }, g);
      el("text", { x: ml - 6, y: Y(t) + 4, class: "tick", "text-anchor": "end" }, g, fmt(t, 1) + "%");
    }
    let prev = null;
    for (let k = 0; k <= L; k++) {
      if (m[k] === null) {
        el("text", { x: X(k), y: bot + 2, class: "novisit", "text-anchor": "middle" }, g, "no visit");
        continue;
      }
      const v = m[k] / 100;
      if (prev) el("line", { x1: prev[0], y1: prev[1], x2: X(k), y2: Y(v), class: "mline" }, g);
      prev = [X(k), Y(v)];
      el("circle", { cx: X(k), cy: Y(v), r: 5, class: "mdot" }, g);
      el("text", { x: X(k), y: Y(v) - 9, class: "mval", "text-anchor": "middle" }, g, fmt(v, 2));
    }
    // recorded treatment
    const yT = 186;
    el("text", { x: 8, y: yT + 4, class: "rowlab" }, g, "Recorded treatment");
    el("line", { x1: X(0) - colW / 2 + 4, x2: X(L) + colW / 2 - 4, y1: yT, y2: yT, class: "first" }, g);
    if (a >= 0) {
      el("rect", { x: X(a) - colW / 2 + 4, y: yT - 7, width: (L - a + 1) * colW - 8, height: 14, rx: 4, class: "intens" }, g);
      el("text", { x: X(a) - colW / 2 + 10, y: yT + 4, class: "inlab" }, g, "intensified");
    } else {
      el("text", { x: X(0) - colW / 2 + 6, y: yT - 8, class: "tick" }, g, "first-line throughout");
    }
    // the two clones
    const texts = [];
    [[tLo, 246], [tHi, 306]].forEach(([t, y]) => {
      const cl = clone(i, Math.round(t * 100));
      el("text", { x: 8, y: y - 4, class: "rowlab" }, g, `Clone: intensify at ${fmt(t, 1)}`);
      el("text", { x: 8, y: y + 12, class: "rowsub" }, g, "weight below");
      cl.rows.forEach((r) => {
        el("rect", { x: X(r.k) - colW / 2 + 3, y: y - 9, width: colW - 6, height: 18, rx: 4, class: "follow" }, g);
        el("text", { x: X(r.k), y: y + 26, class: "wval", "text-anchor": "middle" }, g, fmt(r.w, r.w < 10 ? 2 : 1));
      });
      const e = cl.end;
      if (e.why) {
        el("text", { x: X(e.k), y: y + 6, class: "cens", "text-anchor": "middle" }, g, "✕");
        texts.push(`<b>Intensify at ${fmt(t, 1)}:</b> ${e.lost ? "lost to follow-up" : "censored"} in quarter ${e.k + 1} (${esc(e.why)}); it counted for the strategy in ${cl.rows.length} quarter${cl.rows.length === 1 ? "" : "s"} before.`);
      } else if (e.event) {
        el("text", { x: X(e.k), y: y + 5, class: "evt", "text-anchor": "middle" }, g, "◆");
        const w = cl.rows.length ? cl.rows[cl.rows.length - 1].w : 1;
        texts.push(`<b>Intensify at ${fmt(t, 1)}:</b> followed the strategy until ${esc(e.event)} in quarter ${e.k + 1}; that event counts ${fmt(w, 2)} times in the weighted risk.`);
      } else {
        const w = cl.rows.length ? cl.rows[cl.rows.length - 1].w : 1;
        texts.push(`<b>Intensify at ${fmt(t, 1)}:</b> followed the strategy for all ${K} quarters, event-free; final weight ${fmt(w, 2)}.`);
      }
    });
    const yO = 352;
    el("text", { x: 8, y: yO + 4, class: "rowlab" }, g, "Outcome");
    // follow-up ends early only with an event, a death or a loss, so status 0 means all 12 quarters
    const outText = ["event-free at three years", "MACE", "death from another cause", "lost to follow-up"][st];
    el("text", { x: X(L), y: yO + 4, class: st === 1 ? "evt" : "tick", "text-anchor": "middle" }, g,
       st === 1 ? "◆ MACE" : st === 2 ? "† death" : st === 3 ? "lost" : "✓");
    $("pt-text").innerHTML = `Patient ${i + 1} of ${C.n.toLocaleString("en")}: ${outText}${st ? ` in quarter ${L + 1}` : ""}. `
      + texts.join(" ");
  }

  /* -------------------------------------------------------------------- tool 3: the whole study */

  function studyTable(study) {
    const s = $("st-scenario").value, t = $("st-target").value;
    const rows = study.est.filter((r) => r.scenario === s && r.target === t);
    const ord = Object.keys(study.estimators);
    rows.sort((x, y) => ord.indexOf(x.estimator) - ord.indexOf(y.estimator));
    const rd = t === "rd";
    const v = (x) => rd ? pts(x) : pct(x);
    let h = `<table><thead><tr><th>Estimator</th><th class="num">Mean estimate</th><th class="num">Bias (MC SE)</th>`
      + `<th class="num">Empirical SE</th><th class="num">Model SE / empirical</th><th class="num">RMSE</th>`
      + `<th class="num">95% coverage</th>${rd ? '<th class="num">Interval excludes 0</th>' : ""}</tr></thead><tbody>`;
    for (const r of rows) {
      const cls = r.estimator === study.proposed ? ' class="hl"' : "";
      const low = r.coverage < 90 ? " lowcov" : "";
      h += `<tr${cls}><th scope="row">${esc(study.estimators[r.estimator])}</th><td class="num">${v(r.mean_estimate)}</td>`
        + `<td class="num">${pts(r.bias)} <span class="ci">(${fmt(100 * r.bias_se, 2)})</span></td>`
        + `<td class="num">${fmt(100 * r.emp_se, 2)}</td><td class="num">${fmt(r.se_ratio, 2)}</td>`
        + `<td class="num">${fmt(100 * r.rmse, 2)}</td><td class="num${low}">${fmt(r.coverage, 1)}%</td>`
        + (rd ? `<td class="num">${fmt(r.excl0, 0)}%</td>` : "") + "</tr>";
    }
    $("st-table").innerHTML = h + "</tbody></table>";
    const n = study.nco.find((r) => r.scenario === s), d = study.diag.find((r) => r.scenario === s);
    const truth = rows.length ? rows[0].truth : NaN;
    $("st-note").innerHTML = `${esc(study.scenarios[s])}. ${study.reps[s]} simulated cohorts. True value ${rd ? pts(truth) + " percentage points" : pct(truth)}. `
      + `Errors and standard errors in percentage points. The negative-control check fired (95% interval excluding zero) in `
      + `<b>${fmt(n.fire, 1)}%</b> of cohorts. On average ${pct(d.follow_70, 0)} and ${pct(d.follow_80, 0)} of patients were still following the 7.0 and 8.0 strategies at the last quarter; `
      + `the largest weight averaged ${fmt(d[study.proposed + "_wmax_70"], 0)} and ${fmt(d[study.proposed + "_wmax_80"], 0)}.`;
  }

  /* --------------------------------------------------------------------------------------- start */

  async function main() {
    const status = document.querySelector(".demo .status");
    try {
      const [demo, study] = await Promise.all([load("tte-sample", "assets/demo.json"), load("tte-study", "assets/model.json")]);
      C = decode(demo);
      for (let T = 650; T <= 950; T += 5) GRID.push(T);
      CURVE = GRID.map((T) => ({ theta: T / 100, ...analyse(T) }));
      // tool 1
      $("cv-theta").addEventListener("input", () => updateCurve(demo));
      updateCurve(demo);
      checkLine(demo);
      // tool 2
      const pick = $("pt-pick"), num = $("pt-num");
      num.max = String(C.n);
      demo.featured.forEach((f) => pick.add(new Option(`${f.label} (no. ${f.i + 1})`, String(f.i))));
      pick.add(new Option("The number on the right", "custom"));
      const show = (i) => { drawPatient(demo, i); num.value = String(i + 1); };
      pick.addEventListener("change", () => { if (pick.value !== "custom") show(parseInt(pick.value, 10)); });
      num.addEventListener("change", () => {
        const i = Math.max(1, Math.min(C.n, parseInt(num.value, 10) || 1)) - 1;
        pick.value = demo.featured.some((f) => f.i === i) ? String(i) : "custom";
        show(i);
      });
      $("pt-random").addEventListener("click", () => {
        const i = Math.floor(Math.random() * C.n);
        pick.value = demo.featured.some((f) => f.i === i) ? String(i) : "custom";
        show(i);
      });
      show(demo.featured.length ? demo.featured[0].i : 0);
      // tool 3
      const ss = $("st-scenario");
      for (const [k, label] of Object.entries(study.scenarios)) ss.add(new Option(label, k));
      ss.addEventListener("change", () => studyTable(study));
      $("st-target").addEventListener("change", () => studyTable(study));
      studyTable(study);
      document.querySelectorAll(".demo .tool").forEach((t) => { t.hidden = false; });
      status.hidden = true;
    } catch (err) {
      status.textContent = "The interactive analysis could not load: " + err.message;
      throw err;
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", main);
  else main();
})();
