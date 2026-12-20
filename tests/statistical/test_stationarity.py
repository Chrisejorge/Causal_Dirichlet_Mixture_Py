"""Against independent one-dimensional integrals. See docs/validation.md for thresholds."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit, gammaln

from cdp.clustering.concentration import grouped_draw, root_draw
from cdp.clustering.state import ClusterState
from cdp.data.preprocessing import prepare_data
from cdp.distributions.gaussian import update_regression
from cdp.inference.imputation import impute
from cdp.inference.metropolis import logistic_step

pytestmark = pytest.mark.statistical


def expectation(f, density, lower=0.0):
    def integrate(fn):
        return quad(fn, lower, np.inf, epsabs=1e-12, epsrel=1e-11)[0]

    return integrate(lambda x: f(x) * density(x)) / integrate(density)


def compare(label, actual, expected, tolerance=0.05):
    print(f"{label} simulated={actual:.8f} independent={expected:.8f} tolerance={tolerance}")
    assert abs(actual - expected) < tolerance


@pytest.mark.parametrize("sizes,k", [((8,), 3), ((3, 5), 4), ((2, 3, 3), 5)])
def test_concentration_partition_law(sizes, k):
    """Direct integrated CRP density; no auxiliary variables in the reference."""
    sizes = np.asarray(sizes)

    def density(a):
        return np.exp((k + 1) * np.log(a) - 1.5 * a + np.sum(gammaln(a) - gammaln(a + sizes)))

    expected = expectation(lambda x: x, density)
    rng = np.random.default_rng(1359 + len(sizes))
    x = 1.0
    out = np.empty(42000)
    for i in range(len(out)):
        if len(sizes) == 1:
            x = root_draw(rng, x, sizes[0], k, 2, 1.5)
        else:
            x = grouped_draw(rng, x, sizes, k, 2, 1.5)
        out[i] = x
    compare(f"alpha, level {len(sizes)}", out[2000:].mean(), expected)


def test_independent_normal(cfg):
    # Project (1,3) onto (1,-1)/sqrt(2) and (1,1)/sqrt(2). Marginal
    # variances after integrating the intercept are s and s+8.
    def marginal(s):
        return np.exp(-2 / s - 4 / (s + 8)) / (s * s * np.sqrt(s * (s + 8)))

    expected_beta = expectation(lambda s: 16 / (s + 8), marginal)
    expected_precision = expectation(lambda s: 1 / s, marginal)
    rng = np.random.default_rng(8178)
    cfg = replace(cfg, outcome_type="continuous")
    s = 1.0
    out = np.empty((22000, 2))
    for i in range(len(out)):
        beta, s = update_regression(rng, np.ones((2, 1)), np.array([1.0, 3.0]), np.zeros(1), s, cfg)
        out[i] = beta[0], 1 / s
    compare("independent intercept", out[2000:, 0].mean(), expected_beta)
    compare("independent precision", out[2000:, 1].mean(), expected_precision)


@pytest.mark.parametrize("policy,prior", [("validated", "scaled"), ("matlab", "independent")])
def test_integrated_normal(cfg, policy, prior):
    cfg = replace(cfg, outcome_type="continuous", policy=policy, continuous_prior=prior)
    rng = np.random.default_rng(9237)
    a = np.ones((2, 1))
    y = np.array([1.0, 3.0])
    out = np.empty((12000, 2))
    for i in range(len(out)):
        beta, s = update_regression(rng, a, y, np.zeros(1), 1, cfg)
        out[i] = beta[0], s
    expected_variance = (4 / 9) * (out[:, 1] if policy == "validated" else 1)
    compare(
        f"{policy} standardized variance",
        np.var((out[:, 0] - 16 / 9) / np.sqrt(expected_variance)),
        1.0,
    )
    compare(f"{policy} integrated precision", np.mean(1 / out[:, 1]), 9 / 11)


def test_continuous_imputation(cfg):
    cfg = replace(cfg, imputation_scale=1.0)
    n = 8000
    inputs = np.full((n + 1, 1), np.nan)
    inputs[-1, 0] = 0.0
    d = prepare_data(inputs, np.r_[np.ones(n), 0.0], np.zeros(n + 1), cfg)
    s = ClusterState.empty(d, cfg)
    s.z[:] = 0
    s.gamma[0] = [0.0, 1.25]
    s.beta[0] = [0.0, 0.0, -0.5]
    rng = np.random.default_rng(7117)
    for _ in range(80):
        impute(s, d, cfg, rng)

    def density(x):
        return np.exp(-x * x / 2) * expit(1.25 * x) * expit(0.5 * x)

    compare("imputed covariate", d.x[:-1, 0].mean(), expectation(lambda x: x, density, -np.inf))


def test_logistic_stationarity(cfg):
    cfg = replace(cfg, mh_scale=1.3)
    rng = np.random.default_rng(12341)
    b = np.zeros(1)
    out = np.empty(37000)
    for i in range(len(out)):
        b, _ = logistic_step(
            rng, b, np.ones((4, 1)), np.array([0.0, 1.0, 1.0, 1.0]), np.zeros(1), 4.0, cfg
        )
        out[i] = b[0]

    def density(x):
        return np.exp(-x * x / 8) * expit(x) ** 3 * expit(-x)

    compare(
        "logistic intercept", out[2000:].mean(), expectation(lambda x: x, density, -np.inf), 0.07
    )


def test_preconditioned_kernel(cfg):
    from cdp.inference.metropolis import preconditioned_increments

    rng = np.random.default_rng(1816)
    design = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [1.0, 0.0]])
    steps = preconditioned_increments(rng, design, 4.0, 100000, 1.4)
    # Precision = [[1.25,.25],[.25,1]]. Inverse by the 2x2 determinant.
    cov = np.array([[1.0, -0.25], [-0.25, 1.25]]) * (1.4**2 / 2) / (1.25 - 0.25**2)
    np.testing.assert_allclose(np.cov(steps.T), cov, atol=0.03, rtol=0)
    cfg = replace(cfg, mh_scale=2.4, mh_proposal="preconditioned", mh_steps=5)
    b = np.zeros(1)
    out = np.empty(7400)
    for i in range(len(out)):
        b, _ = logistic_step(
            rng, b, np.ones((4, 1)), np.array([0.0, 1.0, 1.0, 1.0]), np.zeros(1), 4.0, cfg
        )
        out[i] = b[0]

    def density(x):
        return np.exp(-x * x / 8) * expit(x) ** 3 * expit(-x)

    compare(
        "preconditioned logistic intercept",
        out[400:].mean(),
        expectation(lambda x: x, density, -np.inf),
        0.07,
    )
