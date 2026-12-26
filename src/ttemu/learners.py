"""Logistic learners and a cross-fitted ensemble ("super learner"), in NumPy.

Every learner is a penalised logistic regression fitted by Newton's method with step-halving, which
accepts fractional outcomes (the pseudo-outcomes of sequential regression lie in [0, 1]) and
observation weights. They differ in their features:

* ``glm``: main terms;
* ``spline``: main terms plus linear-spline (hinge) terms at the quartiles of each continuous feature;
* ``interact``: splines plus the pairwise products of a few key features (``inter``), with a stronger
  ridge penalty;
* ``mean``: the intercept only.

``CrossFit`` splits patients (not rows) into folds, fits every learner on all folds but one, and
predicts each patient only with models that did not see that patient. Convex ensemble weights
minimise the cross-validated log-loss of the out-of-fold predictions (van der Laan, Polley and
Hubbard 2007).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

EPS = 1e-6


def expit(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=float)))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def loglik(eta, y, w):
    """Weighted Bernoulli log-likelihood at linear predictor ``eta`` (``y`` may be fractional)."""
    return float(np.sum(w * (y * eta - np.logaddexp(0.0, eta))))


class Logistic:
    """Ridge-penalised logistic regression on standardised features, fitted by Newton's method with
    step-halving, so that every iteration increases the penalised likelihood (plain Newton can diverge
    when an outcome is rare and a feature nearly separates it)."""

    def __init__(self, lam: float = 1e-5, iters: int = 30):
        self.lam, self.iters = lam, iters

    def fit(self, X, y, w=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
        self.mu = X.mean(0) if len(X) else np.zeros(X.shape[1])
        sd = X.std(0) if len(X) else np.ones(X.shape[1])
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        Xs = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        p_dim = Xs.shape[1]
        pen = self.lam * max(w.sum(), 1.0) * np.r_[0.0, np.ones(p_dim - 1)]
        ybar = np.clip(np.average(y, weights=w) if w.sum() > 0 else 0.5, 1e-4, 1 - 1e-4)
        beta = np.zeros(p_dim)
        beta[0] = np.log(ybar / (1 - ybar))

        def objective(b):
            return loglik(Xs @ b, y, w) - 0.5 * np.sum(pen * b * b)

        obj = objective(beta)
        for _ in range(self.iters):
            p = expit(Xs @ beta)
            W = w * p * (1 - p)
            grad = Xs.T @ (w * (y - p)) - pen * beta
            H = (Xs * W[:, None]).T @ Xs + np.diag(pen + 1e-9)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, grad, rcond=None)[0]
            t = 1.0
            while True:
                new = objective(beta + t * step)
                if new >= obj - 1e-10 * (1.0 + abs(obj)) or t < 1e-6:
                    break
                t *= 0.5
            beta, obj = beta + t * step, new
            if np.max(np.abs(t * step)) < 1e-6:
                break
        self.beta = beta
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return expit(self.beta[0] + ((X - self.mu) / self.sd) @ self.beta[1:])


class Learner:
    """A logistic learner on a feature expansion of the columns ``X``; ``cont`` marks continuous columns."""

    def __init__(self, kind: str, cont, inter=None, lam: float | None = None):
        self.kind = kind
        self.cont = np.asarray(cont, dtype=bool)
        self.inter = np.arange(len(self.cont)) if inter is None else np.asarray(inter)
        default = {"glm": 1e-5, "spline": 1e-4, "interact": 2e-3, "mean": 0.0}[kind]
        self.lam = default if lam is None else lam

    def _features(self, X):
        if self.kind == "mean":
            return np.zeros((len(X), 0))
        cols = [X]
        if self.kind in ("spline", "interact"):
            for j, knots in self.knots:
                cols.append(np.maximum(X[:, [j]] - knots[None, :], 0.0))
        if self.kind == "interact":
            iu = np.triu_indices(len(self.inter), 1)
            cols.append(X[:, self.inter[iu[0]]] * X[:, self.inter[iu[1]]])
        return np.hstack(cols)

    def fit(self, X, y, w=None):
        X = np.asarray(X, dtype=float)
        self.knots = []
        if self.kind in ("spline", "interact") and len(X):
            for j in np.flatnonzero(self.cont):
                k = np.unique(np.quantile(X[:, j], [0.25, 0.5, 0.75]))
                k = k[(k > X[:, j].min()) & (k < X[:, j].max())]
                if len(k):
                    self.knots.append((j, k))
        self.model = Logistic(self.lam).fit(self._features(X), y, w)
        return self

    def predict(self, X):
        return self.model.predict(self._features(np.asarray(X, dtype=float)))


LIBRARY = ("glm", "spline", "interact", "mean")


def _logloss(p, y, w):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / max(w.sum(), 1e-12)


def convex_weights(P, y, w):
    """Convex weights for the columns of ``P`` (predicted probabilities) minimising the log-loss."""
    L = P.shape[1]
    if L == 1:
        return np.ones(1)

    def f(a):
        e = np.exp(a - a.max())
        return _logloss(P @ (e / e.sum()), y, w)

    res = minimize(f, np.zeros(L), method="L-BFGS-B")
    e = np.exp(res.x - res.x.max())
    return e / e.sum()


class Single:
    """One learner fitted on all rows (no cross-fitting); the interface of ``CrossFit``."""

    def __init__(self, kind: str, cont):
        self.kind, self.cont = kind, cont

    def fit(self, X, y, w=None, pid=None):
        self.model = Learner(self.kind, self.cont).fit(X, y, w)
        return self

    def predict(self, X, pid=None):
        return self.model.predict(X)


class CrossFit:
    """Cross-fitted convex ensemble of ``library`` learners, with patients assigned to ``folds``."""

    def __init__(self, folds: np.ndarray, cont, inter=None, library=LIBRARY):
        self.folds = np.asarray(folds)
        self.V = int(self.folds.max()) + 1
        self.cont, self.inter, self.library = cont, inter, library

    def fit(self, X, y, w=None, pid=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
        f = self.folds[pid]
        self.models = []
        oof = np.zeros((len(y), len(self.library)))
        for v in range(self.V):
            tr, te = f != v, f == v
            ms = [Learner(kind, self.cont, self.inter).fit(X[tr], y[tr], w[tr]) for kind in self.library]
            self.models.append(ms)
            if te.any():
                oof[te] = np.column_stack([m.predict(X[te]) for m in ms])
        self.alpha = convex_weights(oof, y, w)
        self.cv_risk = np.array([_logloss(oof[:, j], y, w) for j in range(oof.shape[1])])
        return self

    def predict(self, X, pid):
        X = np.asarray(X, dtype=float)
        f = self.folds[pid]
        out = np.zeros(len(X))
        for v in range(self.V):
            sel = f == v
            if sel.any():
                P = np.column_stack([m.predict(X[sel]) for m in self.models[v]])
                out[sel] = P @ self.alpha
        return out
