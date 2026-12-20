"""Normal/scale mixtures with shape–scale inverse gamma parameterization."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import gammaln

LOG2PI = np.log(2 * np.pi)


def normal_logpdf(x, mean, variance):
    return -0.5 * (LOG2PI + np.log(variance) + np.square(x - mean) / variance)


def leaf_posterior(x, cfg):
    """Return df, scaled inverse-chi-square numerator, mean and mean precision factor."""
    xbar = x.mean(axis=0)
    return _leaf_parameters(len(x), xbar, np.square(x - xbar).sum(axis=0), cfg)


def _leaf_parameters(n, xbar, residual, cfg):
    k = cfg.c0 + n
    numerator = cfg.nu0 * cfg.tau0**2 + residual + cfg.c0 * n / k * np.square(xbar - cfg.mu0)
    return cfg.nu0 + n, numerator, (cfg.c0 * cfg.mu0 + n * xbar) / k, k


def draw_singleton_leaves(rng, x, cfg):
    """One new independent covariate cluster for each input row."""
    df, numerator, center, k = _leaf_parameters(1, x, 0.0, cfg)
    variance = numerator / rng.chisquare(df, size=x.shape)
    return rng.normal(center, np.sqrt(variance / k)), variance


def draw_continuous_leaf(rng, x, cfg):
    # MATLAB mean(1-by-p vector) returns one number. Its variance draw is
    # assigned to an entire row before each conditional mean is sampled.
    pooled = cfg.matlab and len(x) == 1 and x.shape[1] > 1
    values = x.mean(axis=1, keepdims=True) if pooled else x
    df, numerator, center, k = leaf_posterior(values, cfg)
    variance = numerator / rng.chisquare(df, size=values.shape[1])
    if pooled:
        variance = np.broadcast_to(variance, (x.shape[1],))
    return rng.normal(center, np.sqrt(variance / k)), variance


def prior_x_continuous_logpdf(x, cfg):
    """Student t after integrating each independent leaf's mean and variance."""
    df = cfg.nu0
    scale2 = cfg.tau0**2 * (1 + 1 / cfg.c0)
    log_norm = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(df * np.pi * scale2)
    return log_norm - (df + 1) / 2 * np.log1p(np.square(x - cfg.mu0) / (scale2 * df))


@dataclass(slots=True)
class RegressionConditional:
    mean: np.ndarray
    chol_precision: np.ndarray

    def draw(self, rng, multiplier=1.0):
        residual = solve_triangular(
            self.chol_precision.T, rng.standard_normal(self.mean.shape), check_finite=False
        )
        return self.mean + np.sqrt(multiplier) * residual


def coefficient_conditional(design, y, prior_mean, prior_variance, noise_variance=1.0):
    """Unscaled prior conditional or unit-noise factor of the scaled conditional."""
    precision = design.T @ design / noise_variance
    precision.flat[:: len(prior_mean) + 1] += 1 / prior_variance
    chol = np.linalg.cholesky(precision)
    rhs = prior_mean / prior_variance + (design.T @ y) / noise_variance
    return RegressionConditional(cho_solve((chol, True), rhs, check_finite=False), chol)


def variance_conditional(design, y, beta, cfg, *, integrated_center=None):
    """With integrated_center, beta is the scaled posterior mean for the marginal IG."""
    residual = y - design @ beta
    quadratic = residual @ residual
    if integrated_center is not None:
        diff = beta - integrated_center
        quadratic += diff @ diff / cfg.beta_variance
    return cfg.sigma_shape + len(y) / 2, cfg.sigma_scale + 0.5 * quadratic


def update_regression(rng, design, y, center, sigma2, cfg):
    if cfg.continuous_prior == "independent" and not cfg.matlab:
        conditional = coefficient_conditional(design, y, center, cfg.beta_variance, sigma2)
        beta = conditional.draw(rng)
        shape, scale = variance_conditional(design, y, beta, cfg)
        return beta, scale / rng.gamma(shape)
    conditional = coefficient_conditional(design, y, center, cfg.beta_variance)
    shape, scale = variance_conditional(design, y, conditional.mean, cfg, integrated_center=center)
    sigma2 = scale / rng.gamma(shape)
    return conditional.draw(rng, 1.0 if cfg.matlab else sigma2), sigma2
