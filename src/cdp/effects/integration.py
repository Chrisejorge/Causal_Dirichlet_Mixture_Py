"""Posterior predictive integration of X, including the three possible new suffixes."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, log_expit, logsumexp

from cdp.clustering.assignment import Paths, path_table, paths
from cdp.distributions.bernoulli import bernoulli_logpmf
from cdp.distributions.gaussian import normal_logpdf
from cdp.distributions.priors import draw_omega, draw_psi, draw_theta, prior_x_logpdf


@dataclass(slots=True)
class PriorDraws:
    """Common random numbers across iterations. Use a stream independent of inference."""

    beta: np.ndarray
    gamma: np.ndarray

    @classmethod
    def generate(cls, rng, prior, cfg):
        beta = (
            draw_theta(rng, cfg, prior, cfg.n_prior_draws)[0]
            if cfg.binary or cfg.matlab
            else prior.beta[None, :]
        )
        return cls(beta, draw_psi(rng, cfg, prior, cfg.n_prior_draws))


@dataclass(slots=True)
class Mixture:
    table: Paths
    beta: np.ndarray
    gamma: np.ndarray
    pi: np.ndarray
    mean: np.ndarray
    variance: np.ndarray

    @classmethod
    def fitted(cls, state):
        j, ell, h = (state.active(d) for d in range(3))
        return cls(
            paths(state),
            state.beta[j],
            state.gamma[ell],
            state.pi[h],
            state.mean[h],
            state.variance[h],
        )


def _simulated_mixture(mix, indices, extra, alpha, rng, prior, cfg):
    """Audit only. MATLAB re-counts predictive paths, including newly sampled nodes."""
    table = mix.table
    js, ji, nj = np.unique(table.theta[indices], return_inverse=True, return_counts=True)
    ls, li, lr, nl = np.unique(
        table.psi[indices], return_index=True, return_inverse=True, return_counts=True
    )
    hs, hi, nh = np.unique(indices, return_index=True, return_counts=True)
    simulated = path_table(nj, nl, nh, ji[li], lr[hi], alpha, multiply=True)
    beta = np.vstack((mix.beta, draw_theta(rng, cfg, prior, 1)[0]))[js]
    gamma = np.vstack((mix.gamma, draw_psi(rng, cfg, prior, len(mix.beta) + 1)))[ls]
    leaves = [
        np.vstack((current, new))[hs]
        for current, new in zip((mix.pi, mix.mean, mix.variance), extra, strict=True)
    ]
    return Mixture(simulated, beta, gamma, *leaves)


def sample_predictive(state, prior, cfg, rng):
    """Draw a path and X for each observation. Return the mixture for conditioning."""
    mix = Mixture.fitted(state)
    m = cfg.n_predictive
    indices = rng.choice(len(mix.table.mass), size=m, p=mix.table.mass)
    h = len(mix.pi)
    p, q = mix.pi.shape[1], mix.mean.shape[1]
    new = indices >= h
    # Independent prior samples under Eq. 4.24, or one shared set per new path in MATLAB.
    size = len(mix.table.mass) - h if cfg.matlab else int(new.sum())
    extra = draw_omega(rng, cfg, p, q, size)
    rows = indices.copy()
    if not cfg.matlab:
        rows[new] = h + np.arange(size)
    pi, mu, var = (
        np.vstack((current, draw))[rows]
        for current, draw in zip((mix.pi, mix.mean, mix.variance), extra, strict=True)
    )
    x = np.column_stack((rng.random((m, p)) < pi, rng.normal(mu, np.sqrt(var)))).astype(
        float, copy=False
    )
    if cfg.matlab:
        mix = _simulated_mixture(mix, indices, extra, state.alpha, rng, prior, cfg)
    return x, mix, indices


def log_x_density(x, mix, cfg):
    """Rows are predictive covariates. Last column is the integrated base density."""
    p = mix.pi.shape[1]
    out = np.zeros((len(x), len(mix.pi) + 1))
    for h in range(len(mix.pi)):
        if p:
            out[:, h] += bernoulli_logpmf(x[:, :p], mix.pi[h], cfg.matlab).sum(axis=1)
        if x.shape[1] > p:
            out[:, h] += normal_logpdf(x[:, p:], mix.mean[h], mix.variance[h]).sum(axis=1)
    out[:, -1] = prior_x_logpdf(x, p, cfg)
    return out


def _log_mean_sigmoid(eta):
    """Fast ordinary case, with a log-domain fallback for very negative linear predictors."""
    mean = expit(eta).mean(axis=1)
    small = mean < 1e-280
    result = np.log(np.where(small, 1.0, mean))
    if small.any():
        result[small] = logsumexp(log_expit(eta[small]), axis=1) - np.log(eta.shape[1])
    return result


def prior_predictions(x, draws, binary):
    """Integrate T and Y over their priors in bounded memory for both interventions."""
    log_t = np.empty((len(x), 2))
    y = np.empty_like(log_t)
    chunk = max(1, 524288 // max(len(draws.gamma), len(draws.beta)))
    for start in range(0, len(x), chunk):
        rows = slice(start, start + chunk)
        xs = x[rows]
        eta = xs @ draws.gamma[:, 1:].T + draws.gamma[:, 0]
        log_t[rows, 0] = _log_mean_sigmoid(-eta)
        log_t[rows, 1] = _log_mean_sigmoid(eta)
        base = xs @ draws.beta[:, 2:].T + draws.beta[:, 0]
        for t in (0, 1):
            z = base + t * draws.beta[:, 1]
            y[rows, t] = _log_mean_sigmoid(z) if binary else z.mean(axis=1)
    return log_t, y


def log_outcome_weights(table, n_outcomes, log_x, log_t):
    """Unnormalized Eq. 4.25 weights. The last column at each level is the prior."""
    leaf = np.minimum(np.arange(len(table.mass)), log_x.shape[1] - 1)
    treatment = np.minimum(table.psi, log_t.shape[1] - 1)
    score = np.log(table.mass) + log_t[:, treatment] + log_x[:, leaf]
    weights = np.empty((len(score), n_outcomes + 1))
    for j in range(n_outcomes + 1):
        weights[:, j] = logsumexp(score[:, table.theta == j], axis=1)
    return weights


def conditional_means(x, mix, draws, cfg):
    """Per-x predictions under control and treatment. Binary outputs are log risks."""
    log_x = log_x_density(x, mix, cfg)
    log_t0, y0 = prior_predictions(x, draws, cfg.binary)
    eta_t = x @ mix.gamma[:, 1:].T + mix.gamma[:, 0]
    eta_y = x @ mix.beta[:, 2:].T + mix.beta[:, 0]
    predictions = np.empty((len(x), 2))
    for t in (0, 1):
        log_t = np.column_stack((log_expit((2 * t - 1) * eta_t), log_t0[:, t]))
        w = log_outcome_weights(mix.table, len(mix.beta), log_x, log_t)
        w -= logsumexp(w, axis=1, keepdims=True)
        y = eta_y + t * mix.beta[:, 1]
        if cfg.binary:
            predictions[:, t] = logsumexp(w + np.column_stack((log_expit(y), y0[:, t])), axis=1)
        else:
            predictions[:, t] = (np.exp(w) * np.column_stack((y, y0[:, t]))).sum(axis=1)
    return predictions
