from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cdp.clustering.state import ClusterState
from cdp.data.preprocessing import prepare_data
from cdp.distributions.priors import Priors
from cdp.inference.imputation import binary_probability, impute
from cdp.inference.sampler import Chain


def test_frame_and_standardization(cfg):
    x = pd.DataFrame(
        {"height": [2.0, 3.0, 4.0, np.nan], "flag": pd.Series([1, 0, 1, None], dtype="Int64")}
    )
    d = prepare_data(x, [0, 1, 0, 1], [1, 0, 0, 1], cfg, ["flag"])
    np.testing.assert_array_equal(d.order, [1, 0])
    np.testing.assert_allclose(d.x[:, 1], [-1, 0, 1, 0])
    np.testing.assert_allclose(
        d.inverse_transform(d.x)[:3], x.to_numpy(dtype=float, na_value=np.nan)[:3]
    )
    assert d.mask.sum() == 2
    with pytest.raises(ValueError, match="indices"):
        prepare_data(x, pd.Series([0, 1, 1, 0], index=[1, 2, 3, 4]), [0, 1, 0, 1], cfg)


def test_missing_value_invisibility(inputs, cfg):
    mask = np.zeros_like(inputs["X"], dtype=bool)
    mask[::2, 0] = True
    mask[1::3, 1] = True
    original = prepare_data(**inputs, config=cfg, missing_mask=mask)
    modified = inputs["X"].copy()
    modified[mask] = np.inf
    changed = prepare_data(**{**inputs, "X": modified}, config=cfg, missing_mask=mask)
    assert original.checksum() == changed.checksum()
    chain = [Chain.create(d, cfg, Priors.estimate(d, cfg), 0).run() for d in (original, changed)]
    np.testing.assert_array_equal(chain[0].effects, chain[1].effects)
    np.testing.assert_array_equal(chain[0].imputed_sum, chain[1].imputed_sum)
    assert chain[0].acceptance[:, 2, 1].sum() == cfg.n_iterations * mask[:, 1].sum()
    np.testing.assert_array_equal(chain[0].data.x[~mask], original.x[~mask])


def test_redaction_precedes_conversion(inputs, cfg):
    mask = np.zeros_like(inputs["X"], dtype=bool)
    mask[3, 0] = mask[2, 1] = True
    original = prepare_data(**inputs, config=cfg, missing_mask=mask)
    hidden = inputs["X"].astype(object)
    hidden[mask] = "unavailable"
    for matrix, explicit in [
        (hidden, mask),
        (pd.DataFrame(hidden), pd.DataFrame(mask)),
        (np.ma.array(hidden, mask=mask), None),
        (np.ma.array(hidden, mask=mask), mask),
    ]:
        data = prepare_data(**{**inputs, "X": matrix}, config=cfg, missing_mask=explicit)
        assert data.checksum() == original.checksum()


@pytest.mark.parametrize("name", ["outcome", "treatment"])
def test_reject_masked_observations(inputs, cfg, name):
    inputs[name] = np.ma.array(inputs[name], mask=np.arange(24) == 1)
    with pytest.raises(ValueError, match="finite"):
        prepare_data(**inputs, config=cfg)


def test_stale_within_row(cfg):
    # Fixed U1 selects X1=1. U2=.57 separates .9/(.75+.9) from .75/(.5+.75).
    class Uniforms:
        def __init__(self):
            self.values = iter([0.1, 0.57])

        def random(self, size):
            return np.full(size, next(self.values))

    for policy, expected in (("validated", 0), ("matlab", 1)):
        config = replace(cfg, policy=policy)
        d = prepare_data([[np.nan, np.nan], [0, 0]], [1, 0], [1, 0], config, [0, 1])
        s = ClusterState.empty(d, config)
        s.z[:] = 0
        s.beta[0] = [0, 0, np.log(3), np.log(3)]
        impute(s, d, config, Uniforms())
        np.testing.assert_array_equal(d.x[0], [1, expected])


def test_conditional_and_simulation(cfg):
    assert binary_probability(
        0.4, np.log(0.8), np.log(0.2), np.log(0.25), np.log(0.75)
    ) == pytest.approx(1 / 3)
    assert binary_probability(0.4, np.log(0.8), np.log(0.2)) == pytest.approx(1 / 7)
    n = 30000
    t = np.ones(n + 1)
    t[-1] = 0
    x = np.full((n + 1, 1), np.nan)
    x[-1] = 0.0
    for policy, expected in (("validated", 1 / 3), ("matlab", 8 / 11)):
        config = replace(cfg, policy=policy)
        d = prepare_data(x, t, np.zeros(n + 1), config, [0])
        s = ClusterState.empty(d, config)
        s.z[:] = 0
        s.beta[0] = [-np.log(4), 0.0, 2 * np.log(4)]
        s.gamma[0] = [-np.log(3), 2 * np.log(3)]
        s.pi[0] = 0.4
        impute(s, d, config, np.random.default_rng(45))
        assert abs(d.x[:n].mean() - expected) < 5 * np.sqrt(expected * (1 - expected) / n)


@pytest.mark.parametrize(
    "bad",
    [
        {"treatment": [0] * 24},
        {"treatment": [1, 0]},
        {"outcome": [0, 1, 2] * 8},
        {"binary_covariates": [-1]},
        {"binary_covariates": [1]},
        {"binary_covariates": [0, 0]},
        {"missing_mask": np.ones((24, 2), dtype=bool)},
        {"missing_mask": np.zeros((24, 1))},
        {"X": np.full((24, 2), np.inf)},
        {"X": np.zeros(24)},
        {"X": np.ones((24, 2), dtype=complex)},
        {"missing_mask": np.ma.array(np.zeros((24, 2), dtype=bool), mask=True)},
    ],
)
def test_validation(cfg, inputs, bad):
    with pytest.raises(ValueError):
        prepare_data(**{**inputs, **bad}, config=cfg)


@pytest.mark.parametrize(
    "bad",
    [
        {"n_iterations": 0},
        {"burn_in": 12},
        {"effect_interval": 13},
        {"n_auxiliary": 0},
        {"initial_alpha": [1.0, 2.0]},
        {"mh_scale": -1.0},
        {"policy": "none"},
        {"check_every": False},
    ],
)
def test_config_validation(cfg, bad):
    with pytest.raises(ValueError):
        replace(cfg, **bad)


def test_nonfinite_scale_and_unsupported_reference_mask(cfg, inputs):
    with pytest.raises(ValueError, match="Rescale"):
        prepare_data([[1.0e300], [-1.0e300]], [0, 1], [1, 0], cfg)
    with pytest.raises(ValueError, match="binary outcome"):
        prepare_data(
            [[1.0], [np.nan]],
            [0, 1],
            [1.0, 2.0],
            replace(cfg, outcome_type="continuous", policy="matlab"),
        )
    inputs["outcome"][:] = 0
    data = prepare_data(**inputs, config=cfg)
    prior = Priors.estimate(data, cfg)
    assert "outcome" in prior.regularized and np.isfinite(prior.beta).all()
