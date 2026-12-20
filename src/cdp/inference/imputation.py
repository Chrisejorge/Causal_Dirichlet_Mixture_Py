"""Sequential posterior imputation conditional on the current nested path."""

import numpy as np
from scipy.special import expit

from cdp.distributions.bernoulli import logistic_logpmf
from cdp.distributions.gaussian import normal_logpdf


def binary_probability(pi, log_y0, log_y1, log_t0=0.0, log_t1=0.0):
    """Normalized probability of X_r=1 given the observed Y,T and remaining X."""
    odds = np.log(pi) - np.log1p(-pi)
    return expit(odds + (log_y1 - log_y0) + (log_t1 - log_t0))


def impute(state, data, cfg, rng):
    """One systematic scan over coordinates. Rows are conditionally independent."""
    accepted = attempted = 0
    base = data.x.copy() if cfg.matlab else data.x
    for r in np.flatnonzero(data.mask.any(axis=0)):
        n, total = _impute_coordinate(state, data, cfg, rng, r, base)
        accepted += n
        attempted += total
    return accepted, attempted


def _impute_coordinate(state, data, cfg, rng, r, base):
    rows = np.flatnonzero(data.mask[:, r])
    j, ell, h = state.z[rows].T
    beta, gamma = state.beta[j], state.gamma[ell]
    t, y = data.t[rows], data.y[rows]
    x = base[rows].copy()
    x[:, r] = 0.0
    offset_y = beta[:, 0] + beta[:, 1] * t + np.einsum("ij,ij->i", beta[:, 2:], x)
    offset_t = gamma[:, 0] + np.einsum("ij,ij->i", gamma[:, 1:], x)
    is_binary = r < data.p_binary
    if cfg.matlab and is_binary:
        y = np.ones_like(y)

    def observed(value):
        eta_y = offset_y + value * beta[:, 2 + r]
        if cfg.binary:
            ll = logistic_logpmf(y, eta_y, cfg.matlab and not is_binary)
        else:
            ll = normal_logpdf(y, eta_y, state.sigma2[j])
        if not cfg.matlab:
            ll += logistic_logpmf(t, offset_t + value * gamma[:, 1 + r])
        return ll

    if is_binary:
        prob = binary_probability(state.pi[h, r], observed(0.0), observed(1.0))
        data.x[rows, r] = rng.random(len(rows)) < prob
        return 0, 0
    else:
        index = r - data.p_binary
        mu, var = state.mean[h, index], state.variance[h, index]
        old = base[rows, r]
        proposal = rng.normal(old, cfg.imputation_scale)
        ratio = (
            observed(proposal)
            - observed(old)
            + normal_logpdf(proposal, mu, var)
            - normal_logpdf(old, mu, var)
        )
        keep = -rng.exponential(size=len(rows)) < ratio
        data.x[rows, r] = np.where(keep, proposal, old)
        return int(keep.sum()), len(rows)
