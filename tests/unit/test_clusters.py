from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import bernoulli, norm

from cdp.clustering.assignment import Proposals, assignment_log_masses, insert, paths, sweep
from cdp.clustering.concentration import root_parameters, update_concentrations
from cdp.clustering.state import ClusterState
from cdp.distributions.priors import Priors
from cdp.inference.gibbs import initialize, log_likelihood, update_parameters


def one_node(data, cfg, n):
    s = ClusterState.empty(data, cfg)
    s.create(0)
    s.create(1, 0)
    s.create(2, 0)
    for i in range(n):
        s.add(i, 0, 0, 0)
    return s


def test_assignment_hand_example(data, cfg):
    state = one_node(data, cfg, 2)
    table = paths(state)
    np.testing.assert_allclose(table.mass, np.array([8, 4, 6, 9]) / 27)
    np.testing.assert_allclose(paths(state, 2).mass, np.array([8, 2, 2, 3, 3, 4.5, 4.5]) / 27)
    aux = Proposals(
        np.zeros((1, 4)),
        np.ones(1),
        np.zeros((2, 3)),
        np.full((3, 1), 0.5),
        np.zeros((3, 1)),
        np.ones((3, 1)),
    )
    scores = assignment_log_masses(state, table, aux, np.array([1.0, 0.0]), 1, 0, cfg)
    np.testing.assert_allclose(np.exp(scores), table.mass * 0.5**3 / np.sqrt(2 * np.pi))
    aux.gamma[0, 0] = np.log(3)
    aux.pi[0] = 0.75
    aux.beta[0, 0] = np.log(3)
    scores = assignment_log_masses(state, table, aux, np.array([1.0, 0.0]), 1, 0, cfg)
    np.testing.assert_allclose(
        np.exp(scores), table.mass * 0.5**3 * norm.pdf(0) * [1, 1.5, 1.5, 0.5]
    )


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_singleton_recycle(data, cfg, depth):
    rng = np.random.default_rng(40)
    prior = Priors.estimate(data, cfg)
    s = one_node(data, cfg, data.n - 1)
    j = s.create(0) if depth == 0 else 0
    ell = s.create(1, j) if depth < 2 else 0
    h = s.create(2, ell)
    s.add(data.n - 1, j, ell, h)
    s.beta[j] = np.arange(4)
    s.gamma[ell] = np.arange(3)
    s.pi[h] = 0.25
    s.mean[h] = 3
    s.sigma2[j] = 2.7
    s.variance[h] = 0.9
    s.validate()
    old, empty = s.remove(data.n - 1)
    assert empty == depth
    table = paths(s, 2)
    aux = Proposals.draw(rng, s, prior, cfg, old, empty)
    index = {0: 5, 1: 3, 2: 1}[depth]
    insert(s, data.n - 1, table, aux, index)
    s.validate()
    np.testing.assert_array_equal(s.z[-1], old)
    np.testing.assert_array_equal(s.beta[j], np.arange(4))
    np.testing.assert_array_equal(s.gamma[ell], np.arange(3))
    assert (s.pi[h], s.mean[h], s.sigma2[j], s.variance[h]) == (0.25, 3, 2.7, 0.9)
    s.counts[2, h] += 1
    with pytest.raises(ValueError, match="count mismatch"):
        s.validate()


@pytest.mark.parametrize("method", ["kmeans", "ward"])
@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_sweep_and_loglike(data, cfg, method, kind):
    cfg = replace(cfg, outcome_type=kind, initialization=method)
    rng = np.random.default_rng(606)
    prior = Priors.estimate(data, cfg)
    s = initialize(data, prior, cfg, rng)
    for _ in range(6):
        sweep(s, data, prior, cfg, rng)
        update_parameters(s, data, prior, cfg, rng)
        update_concentrations(s, cfg, rng)
        s.validate()
        np.testing.assert_allclose(paths(s, 5).mass.sum(), 1)
    ll = 0.0
    for i, (j, ell, h) in enumerate(s.z):
        b, c = data.x[i]
        eta_y = s.beta[j] @ [1, data.t[i], b, c]
        eta_t = s.gamma[ell] @ [1, b, c]
        ll += bernoulli.logpmf(data.t[i], 1 / (1 + np.exp(-eta_t)))
        ll += bernoulli.logpmf(b, s.pi[h, 0]) + norm.logpdf(
            c, s.mean[h, 0], np.sqrt(s.variance[h, 0])
        )
        ll += (
            bernoulli.logpmf(data.y[i], 1 / (1 + np.exp(-eta_y)))
            if cfg.binary
            else norm.logpdf(data.y[i], eta_y, np.sqrt(s.sigma2[j]))
        )
    np.testing.assert_allclose(log_likelihood(s, data, cfg), ll, atol=1e-10)


def test_root_mixture():
    np.testing.assert_allclose(root_parameters(np.exp(-1), 2, 2, 1, 2), [2, 3, 0.25])
    np.testing.assert_allclose(root_parameters(np.exp(-1), 2, 2, 1, 2, True), [2, 3, 1 / 3])
