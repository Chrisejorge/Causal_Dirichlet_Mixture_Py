"""Independent checks on changing the outcome parent of a treatment subtree."""

from dataclasses import replace
from math import gamma, prod

import numpy as np
import pytest
from scipy.special import softmax
from scipy.stats import multivariate_normal

from cdp.clustering.blocks import marginal_loglikelihood, parent_log_mass
from cdp.clustering.state import ClusterState, reparent
from cdp.data.preprocessing import prepare_data
from cdp.distributions.priors import Priors
from cdp.experiments.checkpoint import Checkpoints
from cdp.inference.sampler import Chain


@pytest.mark.parametrize("law", ["independent", "scaled"])
@pytest.mark.parametrize("n,p", [(2, 4), (11, 3), (17, 8)])
def test_integrated_normal(cfg, law, n, p):
    rng = np.random.default_rng(123)
    design = rng.normal(size=(n, p))
    design[:, -1] = design[:, 0]
    y = rng.normal(size=n)
    center = rng.normal(size=p)
    cfg = replace(cfg, outcome_type="continuous", continuous_prior=law, beta_variance=1.4)
    for sigma2 in (0.2, 1.0, 3.7):
        v = cfg.beta_variance * (sigma2 if law == "scaled" else 1)
        cov = sigma2 * np.eye(n) + v * (design @ design.T)
        expected = multivariate_normal.logpdf(y, mean=design @ center, cov=cov)
        assert marginal_loglikelihood(design, y, center, sigma2, cfg) == pytest.approx(
            expected, rel=1e-10, abs=1e-10
        )


def test_conditional_partition_masses():
    # Roots with child sizes (1,2) and (4). Assign a new group of size three.
    def eppf(sizes, alpha):
        return (
            alpha ** len(sizes)
            * gamma(alpha)
            * prod(gamma(n) for n in sizes)
            / gamma(sum(sizes) + alpha)
        )

    def mass(groups):
        return eppf([sum(g) for g in groups], 1.2) * prod(eppf(g, 0.9) for g in groups)

    expected = np.array(
        [mass(((1, 2, 3), (4,))), mass(((1, 2), (4, 3))), mass(((1, 2), (4,), (3,)))]
    )
    for m in (1, 5):
        actual = softmax(parent_log_mass(np.array([3, 4]), 3, 1.2, 0.9, m))
        np.testing.assert_allclose(
            actual,
            np.r_[expected[:2], np.full(m, expected[2] / m)] / expected.sum(),
            rtol=1e-10,
            atol=1e-10,
        )


def test_subtree_lifecycle(data, cfg):
    state = ClusterState.empty(data, cfg)
    j = state.create(0)
    k = state.create(0)
    for idx, parent in enumerate((j, k, k)):
        ell = state.create(1, parent)
        for part in range(2):
            h = state.create(2, ell)
            for i in range(4):
                state.add(8 * idx + 4 * part + i, parent, ell, h)
    state.validate()
    children = state.z[:, 1:].copy()
    assert reparent(state, 0, k) == k
    state.validate()
    assert state.counts[0, k] == data.n and state.sizes[0] == 1
    assert reparent(state, 0, None) == j
    assert reparent(state, 0, None) == j
    assert reparent(state, 1, j) == j
    assert reparent(state, 1, j) == j
    state.validate()
    assert list(state.counts[0, :2]) == [16, 8]
    np.testing.assert_array_equal(state.z[:, 1:], children)
    with pytest.raises(ValueError, match="occupied"):
        reparent(state, 1, 7)
    with pytest.raises(ValueError, match="occupied"):
        reparent(state, 7, 1)


def test_parent_move_settings(cfg):
    assert cfg.parent_move_interval == 0
    with pytest.raises(ValueError, match="validated continuous"):
        replace(cfg, parent_move_interval=1)
    with pytest.raises(ValueError, match="validated continuous"):
        replace(cfg, outcome_type="continuous", policy="matlab", parent_move_interval=1)
    with pytest.raises(ValueError, match="integer"):
        replace(cfg, outcome_type="continuous", parent_move_interval=-1)


@pytest.mark.parametrize("treatment_interval", [0, 3])
def test_restored_after_move(inputs, cfg, tmp_path, treatment_interval):
    if treatment_interval:
        pytest.importorskip("polyagamma")
    cfg = replace(
        cfg,
        outcome_type="continuous",
        parent_move_interval=2,
        new_leaf="conditional",
        treatment_move_interval=treatment_interval,
    )
    inputs["X"][::5] = np.nan
    data = prepare_data(**inputs, config=cfg)
    priors = Priors.estimate(data, cfg)

    def fresh():
        return Chain.create(data, cfg, priors, 0)

    baseline = fresh().run()
    store = Checkpoints(tmp_path, interval=3, resume=True)
    fresh().run(until=7, callback=store)
    resumed = fresh()
    store.restore(resumed)
    assert resumed.iteration == 6
    resumed.run()
    for key, array in baseline.state.arrays().items():
        np.testing.assert_array_equal(array, getattr(resumed.state, key))
    np.testing.assert_array_equal(baseline.trace, resumed.trace)
    np.testing.assert_array_equal(baseline.effects, resumed.effects)
    np.testing.assert_array_equal(baseline.imputed_sum, resumed.imputed_sum)
    np.testing.assert_array_equal(baseline.data.x, resumed.data.x)
    assert baseline.rng.bit_generator.state == resumed.rng.bit_generator.state
    assert baseline.predictive_rng.bit_generator.state == resumed.predictive_rng.bit_generator.state
