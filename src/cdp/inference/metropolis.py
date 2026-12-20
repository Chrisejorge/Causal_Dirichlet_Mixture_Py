"""Symmetric random walk moves for the two logistic regressions."""

import numpy as np
from scipy.linalg import solve_triangular

from cdp.distributions.bernoulli import logistic_logpmf


def logistic_log_target(beta, design, y, center, variance, matlab=False):
    delta = beta - center
    return logistic_logpmf(y, design @ beta, matlab).sum() - 0.5 * (delta @ delta) / variance


def preconditioned_increments(rng, design, variance, steps, scale):
    """Use the logistic Hessian bound. The covariance is fixed conditional on the design."""
    dim = design.shape[1]
    precision = 0.25 * (design.T @ design)
    precision.flat[:: dim + 1] += 1 / variance
    factor = np.linalg.cholesky(precision)
    z = rng.standard_normal((dim, steps))
    directions = solve_triangular(factor.T, z, check_finite=False)
    return directions.T * (scale / np.sqrt(dim))


def logistic_step(rng, current, design, y, center, variance, cfg):
    def target(beta):
        return logistic_log_target(beta, design, y, center, variance, cfg.matlab)

    value = target(current)
    accepted = 0
    increments = None
    if cfg.mh_proposal == "preconditioned":
        increments = preconditioned_increments(rng, design, variance, cfg.mh_steps, cfg.mh_scale)
    for i in range(cfg.mh_steps):
        increment = (
            rng.normal(0.0, cfg.mh_scale, current.shape) if increments is None else increments[i]
        )
        proposed = current + increment
        candidate = target(proposed)
        if -rng.exponential() < candidate - value:
            current, value = proposed, candidate
            accepted += 1
    return current, accepted
