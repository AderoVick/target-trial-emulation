"""Estimators of the risk of an outcome by the end of follow-up under a dynamic treatment strategy.

The strategy ``theta``: intensify treatment at the first visit whose measured marker is at least
``theta``, and never before. A patient *follows* the strategy through quarter k if the treatment
recorded in every quarter up to k is the one the strategy prescribes given the recorded markers.
The target is the risk of the outcome by the end of quarter K had every patient followed the
strategy and no one been lost to follow-up, with the competing event (death) left to happen as it
would: the total effect in the sense of Young et al. (2020).

Five estimators, all of the clone-censor kind (each patient counts for every strategy it is still
following, and stops counting when it deviates):

* ``unadjusted``: Aalen-Johansen risk among followers, unweighted ("naive per-protocol");
* ``ipw``: the same, weighted by the inverse probability of following and of staying under
  follow-up (Robins, Hernan and Brumback 2000; Cain et al. 2010), main-term logistic models;
* ``ice``: iterated conditional expectation (sequential regression) g-computation, main-term
  logistic models (Robins 1986; Bang and Robins 2005);
* ``tmle``: longitudinal targeted maximum likelihood (van der Laan and Gruber 2012), main-term models;
* ``tmle_sl``: the proposed estimator, longitudinal TMLE with every nuisance model a cross-fitted
  ensemble (Chernozhukov et al. 2018; van der Laan, Polley and Hubbard 2007).

Cumulative probabilities of following are bounded below at ``G_MIN`` (weights at most 1/G_MIN).
TMLE intervals use the efficient influence curve; the other three use a nonparametric bootstrap.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .learners import CrossFit, Single, expit, logit, loglik
from .world import Cohort

G_MIN = 0.01
Z95 = 1.959964
ESTIMATORS = ("unadjusted", "ipw", "ice", "tmle", "tmle_sl")
PROPOSED = "tmle_sl"
Q_COLS = ("age", "female", "cvd", "depriv", "m0", "Z", "mlast", "dM", "tsince", "V", "ton")
Q_CONT = (True, False, False, True, True, True, True, True, True, False, True)
GA_COLS = ("age", "female", "cvd", "depriv", "m0", "Z", "M", "dM", "k")
GA_CONT = (True, False, False, True, True, True, True, True, True)
GC_COLS = ("age", "female", "cvd", "depriv", "Z", "mlast", "V", "A", "tsince", "k")
GC_CONT = (True, False, False, True, True, True, False, False, True, True)
# the interaction learner multiplies pairs of these: age, prior CVD, comorbidity, marker, time on treatment
Q_INTER = (0, 2, 4, 5, 6, 10)       # age, cvd, entry marker, Z, last marker, quarters on treatment
GA_INTER = (0, 2, 5, 6, 7, 8)       # age, cvd, Z, marker, its change, quarter
GC_INTER = (0, 4, 5, 6, 7, 9)       # age, Z, last marker, visit, treated, quarter


@dataclass
class Data:
    """A cohort in estimator-ready form, for one outcome (``E``) and its competing event (``F``)."""
    base: np.ndarray     # (n, 5): age, female, cvd, depriv, entry marker
    R: np.ndarray        # at risk at the start of the quarter
    V: np.ndarray
    M: np.ndarray        # measured marker (NaN without a visit)
    mlast: np.ndarray    # last measured marker
    dM: np.ndarray       # change at the last measurement
    tsince: np.ndarray   # quarters since the last measurement
    Z: np.ndarray
    A: np.ndarray
    C: np.ndarray
    E: np.ndarray
    F: np.ndarray

    @property
    def n(self):
        return self.R.shape[0]

    @property
    def K(self):
        return self.R.shape[1]

    def take(self, idx):
        return Data(**{k: getattr(self, k)[idx] for k in self.__dataclass_fields__})


def prepare(c: Cohort, outcome: str = "mace") -> Data:
    n, K = c.R.shape
    M = c.M
    mlast = np.empty((n, K))
    dM = np.zeros((n, K))
    tsince = np.zeros((n, K))
    last = np.full(n, np.nan)
    chg = np.zeros(n)
    ts = np.zeros(n)
    for k in range(K):
        vis = np.isfinite(M[:, k])
        chg = np.where(vis & np.isfinite(last), M[:, k] - np.nan_to_num(last), np.where(vis, 0.0, chg))
        ts = np.where(vis, 0.0, ts + 1.0)
        last = np.where(vis, M[:, k], last)
        mlast[:, k], dM[:, k], tsince[:, k] = last, chg, ts
    mlast = np.nan_to_num(mlast, nan=7.5)
    base = np.column_stack([c.age, c.female, c.cvd, c.depriv, np.nan_to_num(M[:, 0], nan=7.5)])
    if outcome == "mace":
        R, E, F = c.R, c.Y, c.D
    elif outcome == "nco":
        prior = np.zeros_like(c.N)
        prior[:, 1:] = np.cumsum(c.N, axis=1)[:, :-1] > 0
        R = c.R & ~prior
        E = c.N & R
        F = (c.Y | c.D) & R & ~E
    else:
        raise ValueError(outcome)
    return Data(base=base, R=R, V=c.V & R, M=M, mlast=mlast, dM=dM, tsince=tsince, Z=c.Z, A=c.A & R,
                C=c.C & R, E=E & R, F=F)


@dataclass
class Regime:
    theta: float
    d: np.ndarray        # treatment the strategy prescribes
    follow: np.ndarray   # followed the strategy in every quarter up to and including this one
    qfeat: np.ndarray    # (n, K, len(Q_COLS)) history under the strategy


def regime(data: Data, theta: float) -> Regime:
    trig = data.V & (np.nan_to_num(data.M, nan=-np.inf) >= theta)
    d = np.cumsum(trig, axis=1) > 0
    ok = (data.A == d) | ~data.R
    follow = np.cumprod(ok, axis=1).astype(bool)
    ton = np.cumsum(d, axis=1).astype(float)
    n, K = d.shape
    b = np.repeat(data.base[:, None, :], K, axis=1)
    q = np.concatenate([b, np.stack([data.Z, data.mlast, data.dM, data.tsince, data.V.astype(float), ton], axis=2)],
                       axis=2)
    return Regime(theta, d, follow, q)


def _prev(a):
    p = np.zeros_like(a)
    p[:, 1:] = a[:, :-1]
    return p


def g_rows(data: Data):
    """Design matrices of the treatment (at visits of untreated patients) and follow-up models."""
    n, K = data.R.shape
    kk = np.broadcast_to(np.arange(K, dtype=float), (n, K))
    b = np.repeat(data.base[:, None, :], K, axis=1)
    aprev = _prev(data.A)
    sa = data.R & data.V & ~aprev
    XA = np.concatenate([b, np.stack([data.Z, np.nan_to_num(data.M, nan=7.5), data.dM, kk], axis=2)], axis=2)
    XC = np.concatenate([b[:, :, :4], np.stack([data.Z, data.mlast, data.V.astype(float), data.A.astype(float),
                                                 data.tsince, kk], axis=2)], axis=2)
    return sa, XA, XC


def fit_g(data: Data, factory_a, factory_c):
    """P(intensified | visit, untreated, past) and P(lost | past), as (n, K) arrays."""
    n, K = data.R.shape
    sa, XA, XC = g_rows(data)
    pid = np.broadcast_to(np.arange(n)[:, None], (n, K))
    pA = np.full((n, K), np.nan)
    ma = factory_a().fit(XA[sa], data.A[sa].astype(float), None, pid[sa])
    pA[sa] = ma.predict(XA[sa], pid[sa])
    sc = data.R
    pC = np.zeros((n, K))
    mc = factory_c().fit(XC[sc], data.C[sc].astype(float), None, pid[sc])
    pC[sc] = mc.predict(XC[sc], pid[sc])
    return pA, pC


def cum_g(data: Data, reg: Regime, pA, pC):
    """Cumulative probability of following the strategy and staying under follow-up through each quarter."""
    aprev = _prev(data.A)
    dec = data.V & ~aprev & data.R
    gA = np.where(dec, np.where(reg.d, np.nan_to_num(pA), 1.0 - np.nan_to_num(pA)), 1.0)
    return np.cumprod(gA * (1.0 - pC), axis=1)


def weights(cg):
    return 1.0 / np.maximum(cg, G_MIN)


def aalen_johansen(data: Data, reg: Regime, H):
    """Weighted cumulative incidence of the outcome by the end of follow-up among followers."""
    surv, risk = 1.0, 0.0
    for k in range(data.K):
        S = data.R[:, k] & reg.follow[:, k] & ~data.C[:, k]
        w = H[S, k]
        tot = w.sum()
        if tot <= 0:
            break
        he = (w * data.E[S, k]).sum() / tot
        hf = (w * data.F[S, k]).sum() / tot
        risk += surv * he
        surv *= 1.0 - he - hf
    return risk


def _fluctuate(y, q, w):
    """The targeting step: the weighted logistic regression of ``y`` on an intercept with offset
    logit(q), fitted by Newton's method with step-halving (the likelihood is concave in eps)."""
    off = logit(q)
    eps = 0.0
    cur = loglik(off, y, w)
    for _ in range(100):
        p = expit(off + eps)
        h = np.sum(w * p * (1 - p))
        if h <= 0:
            break
        step = np.sum(w * (y - p)) / h
        t = 1.0
        while True:
            new = loglik(off + eps + t * step, y, w)
            if new >= cur - 1e-12 * (1.0 + abs(cur)) or t < 1e-8:
                break
            t *= 0.5
        eps, cur = eps + t * step, new
        if abs(t * step) < 1e-10:
            break
    return eps


def sequential(data: Data, reg: Regime, H, factory, target: bool):
    """Iterated conditional expectations, stratified on followers; targeted if ``target``.
    Returns the risk and each patient's influence-curve value (meaningful when targeted)."""
    n, K = data.R.shape
    pid = np.arange(n)
    qnext = np.zeros(n)
    eic = np.zeros(n)
    for k in range(K - 1, -1, -1):
        R = data.R[:, k]
        S = R & reg.follow[:, k] & ~data.C[:, k]
        P = R & (reg.follow[:, k - 1] if k else True)
        y = data.E[:, k].astype(float)
        if k < K - 1:
            cont = S & ~data.E[:, k] & ~data.F[:, k]
            y = np.where(cont, qnext, y)
        X = reg.qfeat[:, k, :]
        q = np.zeros(n)
        if S.sum() >= 2 and y[S].max() > 0:
            m = factory().fit(X[S], y[S], None, pid[S])
            q[P] = np.clip(m.predict(X[P], pid[P]), 1e-6, 1 - 1e-6)
            if target:
                eps = _fluctuate(y[S], q[S], H[S, k])
                q[P] = expit(logit(q[P]) + eps)
        if target:
            eic[S] += H[S, k] * (y[S] - q[S])
        qnext = q
    psi = float(qnext.mean())
    eic += qnext - psi
    return psi, eic


def _folds(n, rep_seed, V=5):
    rng = np.random.default_rng([rep_seed, 99])
    return rng.permutation(np.arange(n) % V)


def glm_factories():
    return (lambda: Single("glm", Q_CONT), lambda: Single("glm", GA_CONT), lambda: Single("glm", GC_CONT))


def sl_factories(folds):
    return (lambda: CrossFit(folds, Q_CONT, Q_INTER), lambda: CrossFit(folds, GA_CONT, GA_INTER),
            lambda: CrossFit(folds, GC_CONT, GC_INTER))


def point_estimates(data: Data, thetas, which=("unadjusted", "ipw", "ice")):
    """Risks under each strategy from the bootstrap-able estimators (main-term models)."""
    fq, fa, fc = glm_factories()
    pA, pC = fit_g(data, fa, fc)
    out = {}
    for th in thetas:
        reg = regime(data, th)
        if "unadjusted" in which:
            out[("unadjusted", th)] = aalen_johansen(data, reg, np.ones(data.R.shape))
        if "ipw" in which:
            out[("ipw", th)] = aalen_johansen(data, reg, weights(cum_g(data, reg, pA, pC)))
        if "ice" in which:
            out[("ice", th)] = sequential(data, reg, None, fq, target=False)[0]
    return out


def tmle(data: Data, thetas, factories, g=None):
    """Targeted estimates, influence curves and positivity diagnostics for each strategy."""
    fq, fa, fc = factories
    pA, pC = fit_g(data, fa, fc) if g is None else g
    out = {}
    for th in thetas:
        reg = regime(data, th)
        cg = cum_g(data, reg, pA, pC)
        H = weights(cg)
        psi, eic = sequential(data, reg, H, fq, target=True)
        S = data.R & reg.follow & ~data.C
        out[th] = dict(psi=psi, eic=eic, trunc=float((cg[S] < G_MIN).mean()) if S.any() else np.nan,
                       wmax=float(H[S].max()) if S.any() else np.nan,
                       follow_end=float((reg.follow & data.R)[:, -1].sum() / data.n))
    return out, (pA, pC)


def interval(est, se):
    return est - Z95 * se, est + Z95 * se
