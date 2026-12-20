from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit, softmax

from cdp.clustering.assignment import path_table
from cdp.distributions.priors import Priors
from cdp.effects.estimators import contrasts, summarize
from cdp.effects.integration import (
    Mixture,
    PriorDraws,
    conditional_means,
    log_outcome_weights,
    log_x_density,
    prior_predictions,
    sample_predictive,
)
from cdp.inference.gibbs import initialize


@pytest.mark.parametrize("multiply,leaf_total", [(False, 0.5), (True, 3.7)])
def test_leaf_conditional(multiply, leaf_total):
    n = np.array([2])
    parent = np.array([0])
    table = path_table(n, n, n, parent, parent, [1.0, 1.0, 1.0], multiply=multiply)
    assert table.mass[:2] @ [0.6, 0.3] / (4 / 9) == pytest.approx(leaf_total, abs=1e-12)
    lx = np.log([[0.6, 0.3]])
    lt = np.log([[0.7, 0.25]])
    w = np.exp(log_outcome_weights(table, 1, lx, lt))
    np.testing.assert_allclose(
        w, [[4 / 9 * 0.7 * leaf_total + 2 / 9 * 0.25 * 0.3, 1 / 3 * 0.25 * 0.3]]
    )


def test_two_root_predictive_weights_and_means(cfg):
    # Roots have two and one subjects. The first has two treatment subclusters.
    nj = np.array([2, 1])
    ones = np.ones(3)
    table = path_table(nj, ones, ones, np.array([0, 0, 1]), np.arange(3), [1.0, 1.0, 1.0])
    gamma = np.array([[np.log(4), 0], [0.0, 0], [-np.log(4), 0]])
    beta = np.array([[np.log(3), 0.0, 0.0], [-np.log(3), 0.0, 0.0]])
    mix = Mixture(
        table, beta, gamma, np.array([[0.2], [0.5], [0.8]]), np.empty((3, 0)), np.empty((3, 0))
    )
    x = np.array([[1.0], [0.0]])
    draws = PriorDraws(np.zeros((1, 3)), np.zeros((1, 2)))
    pred = conditional_means(x, mix, draws, cfg)
    for i in range(2):
        for t in (0, 1):
            f = np.array([0.2, 0.5, 0.8]) if i == 0 else np.array([0.8, 0.5, 0.2])
            prop = [0.8, 0.5, 0.2] if t else [0.2, 0.5, 0.8]
            leaf = (f + 0.5) / 2
            w = [
                0.5 * (0.25 + prop[0] * leaf[0] + prop[1] * leaf[1]) / 3,
                0.25 * (0.25 + prop[2] * leaf[2]) / 2,
                0.25 * 0.25,
            ]
            expected = np.dot(w, [0.75, 0.25, 0.5]) / sum(w)
            np.testing.assert_allclose(np.exp(pred[i, t]), expected, atol=1e-12)
            logw = log_outcome_weights(table, 2, log_x_density(x, mix, cfg), np.log([prop + [0.5]]))
            np.testing.assert_allclose(softmax(logw[i]), w / np.sum(w), atol=1e-12)
    continuous = conditional_means(x, mix, draws, replace(cfg, outcome_type="continuous"))
    np.testing.assert_allclose(continuous, (np.exp(pred) - 0.5) * 4 * np.log(3), atol=1e-12)


def test_prior_mc(cfg):
    rng = np.random.default_rng(999)
    x = rng.normal(size=(5, 4))
    draws = PriorDraws(rng.normal(size=(7, 6)), rng.normal(size=(7, 5)))
    lt, y = prior_predictions(x, draws, True)
    for i, row in enumerate(x):
        for t in (0, 1):
            expected_t = np.mean([expit((2 * t - 1) * np.dot([1, *row], g)) for g in draws.gamma])
            expected_y = np.mean([expit(np.dot([1, t, *row], b)) for b in draws.beta])
            np.testing.assert_allclose(np.exp([lt[i, t], y[i, t]]), [expected_t, expected_y])
    draws.beta[:] = -10000
    draws.gamma[:] = -10000
    lt, y = prior_predictions(np.zeros((2, 4)), draws, True)
    np.testing.assert_allclose(lt[:, 1], -10000)
    np.testing.assert_allclose(y[:, 1], -20000)


def test_predictive_sampling_frequencies(cfg, data):
    cfg = replace(cfg, n_predictive=60000)
    rng = np.random.default_rng(14)
    prior = Priors.estimate(data, cfg)
    state = initialize(data, prior, cfg, rng)
    x, mix, path = sample_predictive(state, prior, cfg, rng)
    p = mix.table.mass
    error = np.bincount(path, minlength=len(p)) / len(x) - p
    assert np.all(np.abs(error) < 5 * np.sqrt(p * (1 - p) / len(x)))
    new = path >= len(mix.pi)
    assert abs(x[new, 0].mean() - 0.5) < 5 * 0.5 / np.sqrt(new.sum())


def test_rr_and_intervals():
    np.testing.assert_allclose(
        contrasts(np.log([[0.1, 0.4], [0.4, 0.6]]), True), [0.25, 0.5, 0.25, 2]
    )
    np.testing.assert_allclose(contrasts([[-1.0, 2.0], [1.0, 4.0]], False), [0.0, 3.0, 3.0])
    np.testing.assert_allclose(contrasts(np.array([[-2000.0, -1999.0]]), True)[-1], np.e)
    summary = summarize([1, 2, 3, 4, 5], 0.5, 2.0)
    assert summary["covered"] and summary["width"] == 2
    assert summary["sd"] == pytest.approx(np.sqrt(2.5))
    assert not summarize([1, 2, 3, 4, 5], 0.5, 1.0)["covered"]
    reference = summarize([1, 2, 3, 4, 5], 0.5, 1.75, matlab=True)
    assert reference["lower"] == 1.75 and reference["upper"] == 4.25
    assert not reference["covered"]


def test_84_dimensional_extreme_scores(cfg):
    # Direct products of the 44 Gaussian densities underflow. Both treatment
    # logits are beyond the range of direct odds calculation.
    table = path_table(
        np.array([2, 1]),
        np.array([2, 1]),
        np.array([2, 1]),
        np.arange(2),
        np.arange(2),
        np.array([0.5, 1.0, 2.0]),
    )
    gamma = np.zeros((2, 85))
    gamma[:, 0] = (-1000, 1000)
    beta = np.zeros((2, 86))
    beta[:, 0] = (-900, 900)
    mix = Mixture(
        table,
        beta,
        gamma,
        np.array([[1e-50] * 40, [0.5] * 40]),
        np.zeros((2, 44)),
        np.ones((2, 44)),
    )
    x = np.column_stack([np.ones((2, 40)), np.full((2, 44), 1.0e4)])
    x[1, 40:] *= -1
    draws = PriorDraws(np.zeros((1, 86)), np.zeros((1, 85)))
    density = log_x_density(x, mix, cfg)
    assert (np.exp(density) == 0).all()
    assert np.isfinite(density).all()
    pred = conditional_means(x, mix, draws, cfg)
    # All occupied X terms vanish relative to the t base. A new leaf under
    # an existing root can still survive. We must keep those terms.
    for t in (0, 1):
        # omega-new + psi-new under each root, then theta-new. Common
        # (n + alpha_theta) and Student t terms cancel across paths.
        scores = []
        for n, p in [(2, 1 - t), (1, t)]:
            scores.append(n * (n * p * 2 / (n + 2) + 0.5) / (n + 1))
        scores.append(0.25)
        expected = (scores[1] + 0.5 * scores[2]) / sum(scores)
        np.testing.assert_allclose(np.exp(pred[:, t]), expected, atol=1.0e-11, rtol=0)
