"""ttemu: emulating a target trial of dynamic treatment strategies from simulated health records.

Modules
-------
world       the simulated health system: patients, visits, a marker, treatment, loss to follow-up,
            major cardiovascular events, competing deaths and a negative-control outcome; the true
            risk under each strategy from a large simulation with no loss to follow-up
learners    ridge-penalised logistic regression, spline and interaction learners, and a cross-fitted
            super learner with convex weights
estimators  clone-censor-weight bookkeeping, inverse probability weighting with a weighted
            Aalen-Johansen estimator, iterated conditional expectation g-computation, and
            longitudinal targeted maximum likelihood estimation with influence-curve intervals
study       one replicate of the simulation study: every estimator on one simulated cohort
"""

__version__ = "1.0.0"
