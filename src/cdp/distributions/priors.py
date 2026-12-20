"""Empirical Bayes centers and base-measure simulation."""

from typing import NamedTuple

import numpy as np

from .bernoulli import bernoulli_logpmf, draw_beta, logistic_center
from .gaussian import draw_singleton_leaves, prior_x_continuous_logpdf


class Priors(NamedTuple):
    beta: np.ndarray
    gamma: np.ndarray
    regularized: tuple[str, ...] = ()

    @classmethod
    def estimate(cls, data, config):
        design_y = np.column_stack((np.ones(data.n), data.t, data.x))
        design_t = np.column_stack((np.ones(data.n), data.x))
        fallback = []
        if config.binary:
            beta, ridge = logistic_center(design_y, data.y)
            if ridge:
                fallback.append("outcome")
        else:
            beta = np.linalg.lstsq(design_y, data.y, rcond=None)[0]
        gamma, ridge = logistic_center(design_t, data.t)
        if ridge:
            fallback.append("treatment")
        return cls(beta, gamma, tuple(fallback))


def draw_theta(rng, cfg, prior, size):
    variance = (
        np.ones(size) if cfg.binary else cfg.sigma_scale / rng.gamma(cfg.sigma_shape, size=size)
    )
    beta = rng.standard_normal((size, len(prior.beta)))
    if not cfg.binary and cfg.scaled:
        beta *= np.sqrt(cfg.beta_variance) * np.sqrt(variance[:, None])
    else:
        beta *= np.sqrt(cfg.beta_variance)
    beta += prior.beta
    return beta, variance


def draw_psi(rng, cfg, prior, size):
    return prior.gamma + np.sqrt(cfg.gamma_variance) * rng.standard_normal((size, len(prior.gamma)))


def draw_omega(rng, cfg, p_binary, p_continuous, size):
    pi = draw_beta(rng, cfg.a0, cfg.b0, (size, p_binary))
    var = cfg.nu0 * cfg.tau0**2 / rng.chisquare(cfg.nu0, (size, p_continuous))
    mean = cfg.mu0 + np.sqrt(var / cfg.c0) * rng.standard_normal((size, p_continuous))
    return pi, mean, var


def prior_x_logpdf(x, p_binary, cfg):
    """Log of the product of independent integrated new-leaf densities."""
    result = np.zeros(len(x))
    if p_binary:
        result += bernoulli_logpmf(x[:, :p_binary], cfg.a0 / (cfg.a0 + cfg.b0)).sum(axis=1)
    if p_binary < x.shape[1]:
        result += prior_x_continuous_logpdf(x[:, p_binary:], cfg).sum(axis=1)
    return result


class ConditionalLeaves(NamedTuple):
    pi: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    log_density: np.ndarray


def conditional_leaves(rng, x, p_binary, cfg):
    """All new paths share a base. A row needs at most one new leaf draw.

    Covariates are fixed throughout allocation. Pre-draw that row's potential
    singleton from the conjugate posterior, independently of its path choice.
    """
    binary = x[:, :p_binary]
    pi = draw_beta(rng, cfg.a0 + binary, cfg.b0 + (1 - binary))
    mean, var = draw_singleton_leaves(rng, x[:, p_binary:], cfg)
    return ConditionalLeaves(pi, mean, var, prior_x_logpdf(x, p_binary, cfg))
