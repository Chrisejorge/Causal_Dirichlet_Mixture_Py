from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import bernoulli, norm, t

from cdp.distributions.base import probabilities
from cdp.distributions.bernoulli import bernoulli_logpmf, beta_posterior, logistic_logpmf
from cdp.distributions.gaussian import (
    coefficient_conditional,
    draw_continuous_leaf,
    leaf_posterior,
    normal_logpdf,
    prior_x_continuous_logpdf,
    variance_conditional,
)
from cdp.inference.metropolis import logistic_log_target


def test_binary():
    assert logistic_logpmf(0, 10000) == -10000
    assert logistic_logpmf(1, -10000) == -10000
    np.testing.assert_allclose(
        bernoulli_logpmf(np.arange(2), 0.6), bernoulli.logpmf(np.arange(2), 0.6)
    )
    np.testing.assert_allclose(logistic_logpmf([0, 1], np.log(3)), np.log([0.25, 0.75]))
    assert beta_posterior(np.array([1, 0, 1]), 1, 2) == (3, 3)
    np.testing.assert_allclose(probabilities([-10001, -10000]), [1 / (1 + np.e), np.e / (1 + np.e)])
    with pytest.raises(FloatingPointError):
        probabilities([-np.inf, -np.inf])


def test_log_target():
    design = np.array([[1.0, 0.0], [1.0, 1.0]])
    b = np.array([0.0, np.log(3.0)])
    actual = logistic_log_target(b, design, np.array([0, 1]), np.zeros(2), 4)
    assert actual == pytest.approx(np.log(0.5 * 0.75) - np.log(3) ** 2 / 8)


def test_continuous_leaf(cfg):
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    df, num, mu, k = leaf_posterior(x, cfg)
    assert df == 4 and k == 2.5
    np.testing.assert_allclose(mu, [1.6, 2.4])
    np.testing.assert_allclose(num, [5.6, 7.6])
    np.testing.assert_allclose(leaf_posterior(x[:1], cfg)[1], [2 + 1 / 3, 2 + 4 / 3])
    np.testing.assert_allclose(normal_logpdf(x, 1, 4), norm.logpdf(x, 1, 2))
    for config in (cfg, replace(cfg, nu0=5, c0=2, mu0=1, tau0=1.7)):
        np.testing.assert_allclose(
            prior_x_continuous_logpdf(x, config),
            t.logpdf(x, config.nu0, loc=config.mu0, scale=config.tau0 * np.sqrt(1 + 1 / config.c0)),
        )


def test_gaussian_scalar(cfg):
    a = np.ones((2, 1))
    y = np.array([1.0, 3.0])
    b = np.zeros(1)
    ind = coefficient_conditional(a, y, b, 4, 4)
    np.testing.assert_allclose(ind.mean, [4 / 3])
    np.testing.assert_allclose(1 / ind.chol_precision**2, [[4 / 3]])
    assert variance_conditional(a, y, np.array([2.0]), cfg) == (2.0, 2.0)
    scaled = coefficient_conditional(a, y, b, 4)
    np.testing.assert_allclose(scaled.mean, [16 / 9])
    np.testing.assert_allclose(4 / scaled.chol_precision**2, [[16 / 9]])
    np.testing.assert_allclose(
        variance_conditional(a, y, scaled.mean, cfg, integrated_center=b), [2.0, 22 / 9]
    )


@pytest.mark.parametrize(
    "policy,centers,numerators",
    [("validated", [2 / 3, 2], [7 / 3, 5]), ("matlab", [4 / 3, 4 / 3], [10 / 3])],
)
def test_continuous_singleton(cfg, policy, centers, numerators):
    expected = np.random.default_rng(123)
    variance = np.broadcast_to(numerators / expected.chisquare(3, len(numerators)), (2,))
    means = centers + np.sqrt(variance / 1.5) * expected.normal(size=2)
    actual = draw_continuous_leaf(
        np.random.default_rng(123), np.array([[1.0, 3.0]]), replace(cfg, policy=policy)
    )
    np.testing.assert_allclose(actual, (means, variance), rtol=1e-12)
