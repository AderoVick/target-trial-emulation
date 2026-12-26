import numpy as np
import pytest
from scipy.optimize import minimize

from ttemu.estimators import (Data, _folds, aalen_johansen, cum_g, fit_g, glm_factories, prepare, regime,
                              sequential, sl_factories, tmle, weights)
from ttemu.learners import CrossFit, Learner, Logistic, convex_weights, expit
from ttemu.world import K, SCENARIOS, Cohort, _draws, _simulate, make_cohort, true_risks


@pytest.fixture(scope="module")
def cohort():
    return make_cohort(SCENARIOS["small"], 3)


def test_cohort_bookkeeping(cohort):
    c = cohort
    assert c.R.shape == (1500, K)
    assert c.R[:, 0].all() and c.V[:, 0].all()                     # everyone starts at risk, with a visit
    assert not (c.R[:, 1:] & ~c.R[:, :-1]).any()                   # nobody re-enters the risk set
    assert not (c.Y & c.D).any()                                   # competing events are exclusive
    assert not ((c.Y | c.D | c.C | c.V | c.A) & ~c.R).any()        # nothing happens outside the risk set
    left = c.C | c.Y | c.D
    assert not (left[:, :-1] & c.R[:, 1:]).any()                   # whoever leaves stays out
    started = c.A[:, 1:] & ~c.A[:, :-1]
    assert not (started & ~c.V[:, 1:]).any()                       # treatment starts only at a visit
    assert not (c.A[:, :-1] & ~c.A[:, 1:] & c.R[:, 1:]).any()      # and is absorbing
    assert np.isfinite(c.M[c.V]).all() and np.isnan(c.M[~c.V]).all()


def test_small_cohort_is_the_start_of_the_base_cohort():
    a, b = make_cohort("small", 5), make_cohort("base", 5)
    assert np.array_equal(a.Y, b.Y[:1500]) and np.allclose(a.Z, b.Z[:1500])


def test_strategy_simulation_follows_the_strategy():
    s = SCENARIOS["base"]
    d = _draws(3000, (77,))
    o = _simulate(s, d, theta=7.5, censor=False)
    trig = np.cumsum(o["V"] & (np.nan_to_num(o["M"], nan=-1) >= 7.5), axis=1) > 0
    assert np.array_equal(o["A"] & o["R"], trig & o["R"])
    assert not o["C"].any()


def test_true_risks_ordered():
    t = true_risks("base", thetas=(7.0, 9.0, np.inf), n=40_000, block=20_000)
    assert 0 < t[("mace", 7.0)] < t[("mace", 9.0)] < t[("mace", np.inf)] < 0.3


def test_regime_follow(cohort):
    data = prepare(cohort)
    reg = regime(data, 8.0)
    # follow is monotone and agrees with the definition quarter by quarter
    assert not (reg.follow[:, 1:] & ~reg.follow[:, :-1]).any()
    ok = (data.A == reg.d) | ~data.R
    assert np.array_equal(reg.follow, np.cumprod(ok, axis=1).astype(bool))
    trig = data.V & (np.nan_to_num(data.M, nan=-1) >= 8.0)
    assert np.array_equal(reg.d, np.cumsum(trig, axis=1) > 0)


def test_logistic_matches_direct_minimisation():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((400, 3))
    y = (rng.random(400) < expit(0.3 + X @ [0.8, -0.5, 0.2])).astype(float)
    m = Logistic(lam=0.0).fit(X, y)

    def nll(b):
        p = expit(b[0] + X @ b[1:])
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))

    b = minimize(nll, np.zeros(4), method="BFGS").x
    assert np.allclose(m.predict(X), expit(b[0] + X @ b[1:]), atol=1e-4)


def test_logistic_accepts_fractional_outcomes():
    X = np.linspace(-1, 1, 50)[:, None]
    y = np.full(50, 0.3)
    assert np.allclose(Logistic(lam=0.0).fit(X, y).predict(X), 0.3, atol=1e-6)


def test_logistic_stays_finite_with_a_rare_nearly_separated_outcome():
    # few events, all at one level of a binary feature, and a tiny penalty: plain Newton steps can
    # overshoot here; with step-halving the fit must still improve on the intercept-only model
    rng = np.random.default_rng(5)
    X = np.column_stack([rng.standard_normal(300), (rng.random(300) < 0.1).astype(float)])
    y = np.zeros(300)
    y[np.flatnonzero(X[:, 1])[:3]] = 1.0
    m = Logistic(lam=1e-5).fit(X, y)
    p = m.predict(X)
    assert np.isfinite(m.beta).all() and 0 < p.mean() < 0.05
    assert abs(p.sum() - y.sum()) < 1e-3                # the score equation for the intercept holds


def test_targeting_step_is_stable_in_the_small_cohort():
    # replicate 0 of the small cohort once drove the targeting step to a risk of 0.95
    data = prepare(make_cohort("small", 0))
    res, _ = tmle(data, (7.0, 8.0), glm_factories())
    assert all(0.02 < res[th]["psi"] < 0.2 for th in (7.0, 8.0))


def test_convex_weights_on_simplex():
    rng = np.random.default_rng(2)
    y = (rng.random(300) < 0.3).astype(float)
    P = np.column_stack([np.full(300, 0.3), np.clip(y * 0.6 + 0.2, 0, 1), np.full(300, 0.5)])
    a = convex_weights(P, y, np.ones(300))
    assert a.min() >= 0 and abs(a.sum() - 1) < 1e-9 and a[1] > 0.5


def test_crossfit_predicts_from_models_that_did_not_see_the_patient():
    rng = np.random.default_rng(3)
    n = 200
    folds = _folds(n, 1)
    X = rng.standard_normal((n, 2))
    y = (rng.random(n) < 0.4).astype(float)
    cf = CrossFit(folds, (True, True)).fit(X, y, None, np.arange(n))
    for i in (0, 57, 123):
        v = folds[i]
        manual = np.array([m.predict(X[[i]])[0] for m in cf.models[v]]) @ cf.alpha
        assert np.isclose(cf.predict(X[[i]], np.array([i]))[0], manual)
    assert len(cf.models) == 5


def test_learner_features_have_the_expected_width():
    X = np.random.default_rng(4).standard_normal((100, 4))
    lr = Learner("interact", (True, True, False, False), inter=(0, 1, 2)).fit(X, (X[:, 0] > 0).astype(float))
    assert lr._features(X).shape[1] == 4 + 2 * 3 + 3


def _no_loss() -> Data:
    """A cohort simulated without loss to follow-up, with treatment erased so that everyone follows
    'never intensify' (the identities below hold for any such data)."""
    s = SCENARIOS["base"]
    dr = _draws(1500, (3,))
    o = _simulate(s, dr, censor=False)
    c = Cohort(age=dr["age"], female=dr["female"], cvd=dr["cvd"], depriv=dr["depriv"], R=o["R"], V=o["V"],
               M=o["M"], Z=o["Z"], A=np.zeros_like(o["A"]), C=o["C"], Y=o["Y"], D=o["D"], N=o["N"], U=dr["U"],
               X=o["X"])
    return prepare(c)


def test_estimators_reduce_to_the_crude_risk_without_censoring_or_deviation():
    d = _no_loss()
    reg = regime(d, np.inf)
    crude = d.E.any(axis=1).mean()
    assert reg.follow[d.R].all()
    assert np.isclose(aalen_johansen(d, reg, np.ones(d.R.shape)), crude, atol=1e-12)
    fq = glm_factories()[0]
    psi, eic = sequential(d, reg, np.ones(d.R.shape), fq, target=True)
    assert np.isclose(psi, crude, atol=1e-6)
    assert abs(eic.mean()) < 1e-8


def test_weights_are_bounded_and_cumulative_g_decreases(cohort):
    data = prepare(cohort)
    pA, pC = fit_g(data, *glm_factories()[1:])
    reg = regime(data, 7.0)
    cg = cum_g(data, reg, pA, pC)
    assert (cg > 0).all() and (cg <= 1).all()
    assert (np.diff(cg, axis=1) <= 1e-12).all()
    assert weights(cg).max() <= 100 + 1e-9


def test_targeted_influence_curve_has_mean_zero(cohort):
    data = prepare(cohort)
    res, _ = tmle(data, (7.0, 8.0), glm_factories())
    for th in (7.0, 8.0):
        assert abs(res[th]["eic"].mean()) < 1e-8
        assert 0 < res[th]["psi"] < 0.5


def test_proposed_estimator_runs_on_the_negative_control(cohort):
    data = prepare(cohort, "nco")
    folds = _folds(data.n, 9)
    res, _ = tmle(data, (7.0, 8.0), sl_factories(folds))
    assert all(0 < res[th]["psi"] < 0.5 for th in (7.0, 8.0))
