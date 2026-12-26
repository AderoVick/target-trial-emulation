"""The simulated cohort: a stylised primary-care cohort with a chronic metabolic disease.

Patients enter on first-line therapy, with a glycaemic marker (a percentage on an HbA1c-like scale),
and are followed for ``K`` = 12 quarters. Each quarter:

1. the true marker moves (an individual set point, slow disease progression and persistent noise,
   minus the effect of treatment), and a comorbidity score rises, faster when the marker is high;
2. a visit may happen, more often when the last measured marker was high, the patient is sicker or
   the last visit was long ago; at a visit the marker is measured, with error;
3. at a visit, a patient not yet on intensified treatment may be intensified. Intensification is
   absorbing, lowers the marker over the following quarters and has a small direct effect on
   cardiovascular risk;
4. the patient may be lost to follow-up (more often after a quarter without a visit);
5. a major adverse cardiovascular event (MACE, the outcome), death from other causes (a competing
   event) or neither; and, independently, a negative-control admission that neither the drug nor
   the marker can cause but that unrecorded frailty makes more likely.

Every coefficient is a simulation parameter chosen to give a plausible-looking cohort, not an
estimate of any real effect. Draws come from independent streams keyed by (seed, replicate, stream),
so scenarios that change only the clinicians' behaviour share every patient, and the small cohort is
the first patients of the base cohort.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

K = 12                  # quarters of follow-up
SEED = 20261225
THETAS = (7.0, 8.0)     # the two strategies compared: intensify at the first visit with marker >= theta
CONTRAST = "RD(7.0 vs 8.0)"


def expit(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=float)))


@dataclass(frozen=True)
class Scenario:
    name: str
    label: str
    n: int = 6000
    a0: float = -1.6            # intensification at a visit: intercept
    a_marker: float = 1.6       # per point of measured marker above 7.5
    a_frail: float = 0.0        # unrecorded frailty -> intensification (hidden confounding)
    nonlinear: bool = False     # threshold-shaped effects and effect modification


SCENARIOS = {
    "base": Scenario("base", "Base: every confounder recorded"),
    "nonlinear": Scenario("nonlinear", "Nonlinear: threshold effects and effect modification", nonlinear=True),
    "strict": Scenario("strict", "Strict guideline: treatment nearly determined by the marker", a0=-0.4, a_marker=4.5),
    "hidden": Scenario("hidden", "Hidden frailty: an unrecorded confounder", a_frail=-0.9),
    "small": Scenario("small", "Small cohort: 1,500 patients", n=1500),
}


@dataclass
class Cohort:
    """What an analyst sees (plus the hidden frailty and true marker, for diagnostics only).

    Arrays are (n, K); quarter k is a row's k-th column. ``R`` marks patients at risk at the start of
    the quarter (alive, event-free, under follow-up); every other time-varying array is meaningful only
    where ``R`` is true. ``M`` is the measured marker (NaN without a visit).
    """
    age: np.ndarray      # standardised age
    female: np.ndarray
    cvd: np.ndarray      # prior cardiovascular disease
    depriv: np.ndarray   # standardised deprivation index
    R: np.ndarray
    V: np.ndarray        # visit
    M: np.ndarray        # measured marker
    Z: np.ndarray        # comorbidity score (recorded every quarter)
    A: np.ndarray        # on intensified treatment
    C: np.ndarray        # lost to follow-up during the quarter
    Y: np.ndarray        # MACE during the quarter
    D: np.ndarray        # death from other causes during the quarter
    N: np.ndarray        # first negative-control admission during the quarter
    U: np.ndarray        # hidden frailty (not for estimation)
    X: np.ndarray        # true marker (not for estimation)

    @property
    def n(self) -> int:
        return self.R.shape[0]


def _draws(n: int, key: tuple) -> dict:
    def rng(i):
        return np.random.default_rng([SEED, *key, i])

    age = (np.clip(rng(0).normal(63.0, 9.0, n), 40, 85) - 63.0) / 9.0
    female = (rng(1).random(n) < 0.45).astype(float)
    U = rng(2).standard_normal(n)
    cvd = (rng(3).random(n) < expit(-1.4 + 0.5 * age + 0.3 * U)).astype(float)
    depriv = rng(4).standard_normal(n)
    setp = 7.45 + 0.15 * depriv + 0.6 * rng(5).standard_normal(n)
    z0 = 0.4 * age + 0.35 * U + 0.25 * depriv + 0.8 * rng(6).standard_normal(n)
    shape = (n, K)
    return dict(age=age, female=female, U=U, cvd=cvd, depriv=depriv, setp=setp, z0=z0,
                e=rng(7).standard_normal(shape), ez=rng(8).standard_normal(shape), em=rng(9).standard_normal(shape),
                uv=rng(10).random(shape), ua=rng(11).random(shape), uc=rng(12).random(shape),
                uy=rng(13).random(shape), un=rng(14).random(shape))


def _simulate(s: Scenario, d: dict, theta: float | None = None, censor: bool = True) -> dict:
    """Run the cohort forward. ``theta=None``: clinicians decide (observed data); a number: every
    patient is intensified at the first visit whose measured marker is at least ``theta`` (``inf``:
    never); ``censor=False`` switches off loss to follow-up (for the true risks)."""
    n = d["age"].shape[0]
    age, female, cvd, depriv, U = d["age"], d["female"], d["cvd"], d["depriv"], d["U"]
    male = 1.0 - female
    out = {k: np.zeros((n, K), dtype=bool) for k in ("R", "V", "A", "C", "Y", "D", "N")}
    out["M"] = np.full((n, K), np.nan)
    out["Z"] = np.zeros((n, K))
    out["X"] = np.zeros((n, K))
    atrisk = np.ones(n, dtype=bool)
    nco = np.zeros(n, dtype=bool)
    ar = 0.4 * d["e"][:, 0]
    z = d["z0"].copy()
    started = np.full(n, -1)
    mlast = np.full(n, np.nan)
    tsince = np.zeros(n)
    a_prev = np.zeros(n, dtype=bool)
    x_prev = None
    for k in range(K):
        if k:
            ar = 0.6 * ar + 0.32 * d["e"][:, k]
            z = z + 0.04 + 0.08 * np.maximum(x_prev - 7.5, 0.0) + 0.12 * d["ez"][:, k]
        q = k - started
        eff = np.where(started >= 0, 0.9 * (1.0 - 0.45 ** q), 0.0)
        x = d["setp"] + 0.06 * k + ar - eff
        if k == 0:
            v = np.ones(n, dtype=bool)
        else:
            pv = expit(0.2 + 0.5 * (mlast - 7.5) + 0.3 * z + 0.4 * (tsince >= 2))
            v = d["uv"][:, k] < pv
        m = x + 0.12 * d["em"][:, k]
        dm = np.where(v & np.isfinite(mlast), m - np.nan_to_num(mlast), 0.0)
        if theta is None:
            if s.nonlinear:
                lp = (s.a0 + 0.7 * (m - 7.5) + 1.7 * (m >= 8.0) + 1.0 * np.maximum(dm, 0.0) - 0.35 * z
                      - 0.25 * age + 0.3 * cvd - 0.4 * z * (age > 0.5))
            else:
                lp = s.a0 + s.a_marker * (m - 7.5) + 0.5 * dm - 0.35 * z - 0.25 * age + 0.3 * cvd
            lp = lp + s.a_frail * U
            start = v & ~a_prev & (d["ua"][:, k] < expit(lp))
        else:
            start = v & ~a_prev & (m >= theta)
        a = a_prev | start
        started = np.where(start, k, started)
        c = censor & (d["uc"][:, k] < expit(-4.4 + 0.35 * depriv + 0.6 * ~v + 0.15 * z))
        if s.nonlinear:
            lpy = (-5.25 + 0.45 * age + 0.6 * cvd + 0.2 * z + 0.25 * male + 0.1 * (x - 7.5)
                   + 0.6 * np.maximum(x - 8.0, 0.0) + 0.35 * U - (0.05 + 0.35 * cvd) * a + 0.25 * z * cvd)
        else:
            lpy = -5.25 + 0.45 * age + 0.7 * cvd + 0.25 * z + 0.25 * male + 0.35 * (x - 7.5) + 0.35 * U - 0.2 * a
        hy = expit(lpy)
        hd = expit(-5.7 + 0.75 * age + 0.35 * z + 0.45 * U + 0.2 * cvd)
        y = d["uy"][:, k] < hy
        dd = ~y & (d["uy"][:, k] < hy + hd)
        nn = d["un"][:, k] < expit(-5.3 + 0.4 * age + 0.5 * female + 0.6 * U + 0.1 * d["z0"])
        live = atrisk & ~c
        out["R"][:, k] = atrisk
        out["V"][:, k] = atrisk & v
        out["M"][:, k] = np.where(atrisk & v, m, np.nan)
        out["Z"][:, k] = z
        out["X"][:, k] = x
        out["A"][:, k] = atrisk & a
        out["C"][:, k] = atrisk & c
        out["Y"][:, k] = live & y
        out["D"][:, k] = live & dd
        out["N"][:, k] = live & nn & ~nco
        nco |= live & nn
        atrisk = live & ~y & ~dd
        mlast = np.where(v, m, mlast)
        tsince = np.where(v, 0.0, tsince + 1.0)
        a_prev = a
        x_prev = x
    return out


def make_cohort(scenario: str | Scenario, rep: int) -> Cohort:
    s = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    d = _draws(s.n, (rep,))
    o = _simulate(s, d)
    return Cohort(age=d["age"], female=d["female"], cvd=d["cvd"], depriv=d["depriv"], R=o["R"], V=o["V"], M=o["M"],
                  Z=o["Z"], A=o["A"], C=o["C"], Y=o["Y"], D=o["D"], N=o["N"], U=d["U"], X=o["X"])


def true_risks(scenario: str | Scenario, thetas=THETAS, n: int = 1_000_000, block: int = 200_000) -> dict:
    """Three-year risks of MACE and of the negative-control admission if every patient followed the
    strategy, with no loss to follow-up, from ``n`` simulated patients (common to every strategy).
    Also the natural course (clinicians decide). Keys: ("mace" | "nco", theta or "natural")."""
    s = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    block = min(block, n)
    sums: dict = {}
    for b in range(n // block):
        d = _draws(block, (10_000 + b,))
        for th in list(thetas) + ["natural"]:
            o = _simulate(s, d, theta=None if th == "natural" else th, censor=False)
            for outc, arr in (("mace", o["Y"]), ("nco", o["N"])):
                sums[(outc, th)] = sums.get((outc, th), 0.0) + arr.any(axis=1).sum()
    return {k: v / (block * (n // block)) for k, v in sums.items()}
