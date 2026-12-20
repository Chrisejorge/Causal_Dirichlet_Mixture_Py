"""Independent treatment partition checks, including nonexchangeable likelihoods."""

from dataclasses import replace
from math import gamma, prod

import numpy as np
import pytest
from scipy.special import log_softmax
from scipy.stats import multivariate_normal

from cdp.clustering.blocks import treatment_log_masses, treatment_weights
from cdp.clustering.state import ClusterState, reparent


def test_reparent_leaf(data, cfg):
    state = ClusterState.empty(data, cfg)
    roots = [state.create(0) for _ in range(2)]
    left, right, other = [state.create(1, roots[j]) for j in [0, 0, 1]]
    for i, parent in enumerate((left, right, right, other)):
        h = state.create(2, parent)
        for row in range(i * 6, (i + 1) * 6):
            state.add(row, state.parent[0, parent], parent, h)
    state.validate()
    old = state.z[:, [0, 2]]
    with pytest.raises(ValueError, match="across outcome"):
        reparent(state, 0, other, depth=1)
    with pytest.raises(ValueError, match="Invalid subtree"):
        reparent(state, -1, left, depth=1)
    assert reparent(state, 0, right, depth=1) == right
    assert state.sizes[1] == 2 and state.counts[1, right] == 18
    state.validate()
    assert reparent(state, 1, None, depth=1) == left
    assert state.sizes[1] == 3 and state.counts[1, left] == 6
    state.validate()
    assert reparent(state, 3, None, depth=1) == other
    state.validate()
    np.testing.assert_array_equal(old, state.z[:, [0, 2]])


def test_settings(cfg):
    assert cfg.treatment_move_interval == 0
    with pytest.raises(ValueError, match="validated"):
        replace(cfg, policy="matlab", treatment_move_interval=2)
    with pytest.raises(ValueError, match="integer"):
        replace(cfg, treatment_move_interval=-1)


@pytest.mark.statistical
def test_pg_moments():
    pytest.importorskip("polyagamma")
    rng = np.random.default_rng(907133)
    for z in (0.0, -2.0, 8.0, 40.0):
        expected = np.tanh(z / 2) / (2 * z) if z else 0.25
        weights = treatment_weights(np.full(100000, z), rng)
        assert weights.shape == (100000,)
        assert np.all(np.isfinite(weights) & (weights > 0))
        print("PG(1,z)", z, "exact", expected, "sample", weights.mean())
        assert abs(weights.mean() / expected - 1) < 0.02


@pytest.mark.parametrize("p", [2, 10])
@pytest.mark.parametrize("leaf", [2, 4, 5])
def test_augmented_scores(leaf, p):
    # Evaluate entire partitions directly in observation space. Integrating out
    # coefficients gives diag(1/weights) + v D D' for the pseudo-responses.
    rng = np.random.default_rng(373)
    parents = np.array([7, 7, 7, 3, 3, 9, 9, 9])
    leaves = np.array([2, 2, 4, 5, 5, 8, 8, 8])
    t = rng.integers(2, size=8)
    x = rng.normal(size=(8, p))
    x[:, 0] = 1
    center = rng.normal(size=p)
    variance = 1.7
    w = np.arange(1, 9) / 10
    b, c = 1.3, 2.2

    def prior(sizes, a):
        return a ** len(sizes) * gamma(a) * prod(gamma(i) for i in sizes) / gamma(a + sum(sizes))

    def log_score(target):
        assignment = np.where(leaves == leaf, target, parents)
        nodes, sizes = np.unique(assignment, return_counts=True)
        mass = np.log(prior(sizes, b))
        for node in nodes:
            rows = assignment == node
            _, sizes = np.unique(leaves[rows], return_counts=True)
            mass += np.log(prior(sizes, c))
            mass += multivariate_normal.logpdf(
                (t[rows] - 0.5) / w[rows],
                mean=x[rows] @ center,
                cov=np.diag(1 / w[rows]) + variance * x[rows] @ x[rows].T,
            )
        return mass

    nodes, scores, _, _ = treatment_log_masses(
        parents, leaves, leaf, x, t, w, center, variance, (b, c)
    )
    np.testing.assert_array_equal(nodes, np.unique(parents[leaves != leaf]))
    expected = [log_score(node) for node in [*nodes, 99]]
    np.testing.assert_allclose(log_softmax(scores), log_softmax(expected), atol=1e-10, rtol=1e-10)
