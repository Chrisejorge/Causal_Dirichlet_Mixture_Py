"""Stable binary likelihoods and logistic empirical prior centers."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit


def logistic_logpmf(y, eta, matlab=False):
    if matlab:
        return bernoulli_logpmf(y, expit(eta), True)
    return log_expit((2 * np.asarray(y, dtype=float) - 1) * eta)


def bernoulli_logpmf(x, prob, matlab=False):
    if matlab:
        return np.log(np.where(x, prob, 1 - prob) + np.finfo(float).eps)
    with np.errstate(divide="ignore"):
        return np.where(x, np.log(prob), np.log1p(-prob))


def beta_posterior(x, a, b):
    successes = x.sum(axis=0)
    return a + successes, b + (len(x) - successes)


def draw_beta(rng, a, b, size=None):
    # Roundoff in rare beta tails must not make a supported Bernoulli event impossible.
    return np.clip(rng.beta(a, b, size), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))


def logistic_center(design, y):
    """Pooled MLE with a recorded N(0,4I) penalty fallback for separation."""

    def target(beta, penalty):
        eta = design @ beta
        nll = -logistic_logpmf(y, eta).sum() + 0.5 * penalty * (beta @ beta)
        return nll, design.T @ (expit(eta) - y) + penalty * beta

    for penalty in (0.0, 0.25):
        fit = minimize(
            target,
            np.zeros(design.shape[1]),
            args=(penalty,),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 500},
        )
        if fit.success and np.isfinite(fit.x).all():
            if penalty or (np.abs(fit.x).max() < 20 and np.any((2 * y - 1) * (design @ fit.x) < 0)):
                return fit.x, bool(penalty)
    raise ArithmeticError("Could not obtain a finite logistic prior center")
