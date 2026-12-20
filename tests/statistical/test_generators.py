"""Validate simulation truths without fitting CDP or reading its scoring code."""

import numpy as np
import pytest

from cdp.experiments.simulation import observed_mar, simulate


@pytest.mark.statistical
@pytest.mark.parametrize("kind,expected", [("binary", (3 / 8, 5 / 8)), ("continuous", (1.5, 2.75))])
def test_known_propensity(kind, expected):
    n = 100000
    data = simulate(n, 983742, kind)
    assert set(data) == {"X", "outcome", "treatment"}
    x, z = data["X"].T
    t, y = data["treatment"], data["outcome"]
    p = 1 / (1 + np.exp(0.4 - 0.8 * x - 0.3 * z))
    for group, contribution in enumerate(((1 - t) * y / (1 - p), t * y / p)):
        observed = contribution.mean()
        se = contribution.std(ddof=1) / np.sqrt(n)
        print(kind, group, "IPW mean", observed, "SE", se)
        assert abs(observed - expected[group]) < 5 * se


def test_observed_only_deletion():
    data = simulate(1000, 3535, "binary")
    before = observed_mar(data, np.random.default_rng(222))
    data["X"][:] = np.nan
    after = observed_mar(data, np.random.default_rng(222))
    np.testing.assert_array_equal(before, after)
    assert before.any() and not before.all()


@pytest.mark.statistical
def test_thesis_sim7():
    from cdp.experiments.simulation import simulate_sim7

    n = 100000
    data = simulate_sim7(n, 51977)
    x, t, y = data["X"], data["treatment"], data["outcome"]
    assert set(data) == {"X", "treatment", "outcome"}
    assert x.shape == (n, 4)
    np.testing.assert_allclose(x.mean(axis=0), 0, atol=0.025)
    np.testing.assert_allclose(np.cov(x.T), 0.7 * np.eye(4) + 0.3, atol=0.025, rtol=0)
    p = 1 / (1 + np.exp(-0.3 * x.sum(axis=1)))
    estimate = t * y / p - (1 - t) * y / (1 - p)
    se = estimate.std(ddof=1) / np.sqrt(n)
    print("Sim-7 IPW ATE", estimate.mean(), "SE", se)
    assert abs(estimate.mean() - 1.5031910926387626) < 5 * se
