"""Analytic checks for the conjugate new-leaf proposal."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import t

from cdp.clustering.assignment import assignment_log_masses, insert, paths, propose
from cdp.clustering.state import ClusterState
from cdp.data.preprocessing import prepare_data
from cdp.distributions.priors import Priors, conditional_leaves
from cdp.inference.sampler import Chain


def test_new_leaf_moments_and_density(cfg):
    x = np.tile([1.0, 0.0, 1.0, 3.0], (50000, 1))
    leaves = conditional_leaves(np.random.default_rng(923), x, 2, cfg)
    expected = 0.25 * t.pdf(1.0, 2, scale=np.sqrt(3)) * t.pdf(3.0, 2, scale=np.sqrt(3))
    np.testing.assert_allclose(leaves.log_density, np.log(expected), atol=1.0e-12, rtol=0)
    z = (leaves.mean - [2 / 3, 2]) / np.sqrt(leaves.variance / 1.5)
    moments = [
        *leaves.pi.mean(0),
        *(1 / leaves.variance).mean(0),
        *leaves.mean.mean(0),
        *(z * z).mean(0),
    ]
    print("conditional beta, precision, mean and standardized second moments", moments)
    np.testing.assert_allclose(
        moments, [2 / 3, 1 / 3, 9 / 7, 3 / 5, 2 / 3, 2, 1, 1], rtol=0, atol=0.025
    )
    assert abs(np.corrcoef(1 / leaves.variance.T)[0, 1]) < 0.025


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_marginal_suffix(data, cfg, depth):
    cfg = replace(cfg, new_leaf="conditional")
    prior = Priors(np.zeros(4), np.zeros(3))
    state = ClusterState.empty(data, cfg)
    state.create(0)
    state.create(1, 0)
    state.create(2, 0)
    i = data.n - 1
    for r in range(i):
        state.add(r, 0, 0, 0)
    j = state.create(0) if depth == 0 else 0
    ell = state.create(1, j) if depth < 2 else 0
    h = state.create(2, ell)
    state.add(i, j, ell, h)
    state.pi[h] = 0.99
    state.mean[h] = 77
    state.beta[j, 0] = np.log(3.0)
    state.gamma[ell, 0] = np.log(4.0)
    old, empty = state.remove(i)
    rng = np.random.default_rng(9182)
    x = np.tile([1.0, 3.0], (data.n, 1))
    leaves = conditional_leaves(rng, x, 1, cfg)
    table = paths(state, 2)
    aux = propose(rng, state, prior, cfg, old, empty, leaves, i)
    # Force the reinsertion proposal, with the upper parameters from the removed path.
    selected = {0: 5, 1: 3, 2: 1}[depth]
    scores = assignment_log_masses(state, table, aux, x[i], 1.0, 1.0, cfg, leaves.log_density[i])
    expected = table.mass[selected] * 0.75 * 0.8 * 0.5 * t.pdf(3.0, 2, scale=np.sqrt(3))
    np.testing.assert_allclose(np.exp(scores[selected]), expected, rtol=1.0e-12)
    # Conditional draws cannot influence allocation weights.
    saved = leaves.mean[i].copy()
    leaves.mean[i] = 999
    again = assignment_log_masses(state, table, aux, x[i], 1.0, 1.0, cfg, leaves.log_density[i])
    np.testing.assert_array_equal(again, scores)
    leaves.mean[i] = saved
    insert(state, i, table, aux, selected)
    state.validate()
    np.testing.assert_array_equal(state.pi[h], leaves.pi[i])
    np.testing.assert_array_equal(state.mean[h], saved)
    np.testing.assert_array_equal(state.variance[h], leaves.variance[i])
    assert state.gamma[ell, 0] == np.log(4.0) and state.beta[j, 0] == np.log(3.0)


@pytest.mark.parametrize("binary", [False, True])
def test_single_kind(inputs, cfg, binary):
    cfg = replace(cfg, new_leaf="conditional", n_auxiliary=1)
    inputs.update(X=inputs["X"][:, [0 if binary else 1]], binary_covariates=[0] if binary else [])
    data = prepare_data(**inputs, config=cfg)
    c = Chain.create(data, cfg, Priors.estimate(data, cfg), 0).run()
    c.state.validate()
    assert np.isfinite(c.effects).all()
    with pytest.raises(ValueError, match="prior leaf"):
        replace(cfg, policy="matlab")
