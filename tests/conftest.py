import numpy as np
import pytest

from cdp.config import ModelConfig
from cdp.data.preprocessing import prepare_data


@pytest.fixture
def inputs():
    rng = np.random.default_rng(107)
    x = np.column_stack((rng.integers(2, size=24), rng.normal(size=24)))
    t = np.tile([0.0, 1.0], 12)
    y = rng.binomial(1, 0.25 + 0.35 * t)
    return dict(X=x, treatment=t, outcome=y, binary_covariates=[0])


@pytest.fixture
def cfg():
    return ModelConfig(
        n_iterations=12, burn_in=4, n_predictive=25, n_prior_draws=32, n_auxiliary=2, check_every=1
    )


@pytest.fixture
def data(inputs, cfg):
    return prepare_data(**inputs, config=cfg)
