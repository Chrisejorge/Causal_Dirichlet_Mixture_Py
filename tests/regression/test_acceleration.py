"""Optional compiler and portable driver must make the same transitions."""

from dataclasses import replace

import numpy as np
import pytest

from cdp.data.preprocessing import prepare_data
from cdp.distributions.priors import Priors
from cdp.experiments.checkpoint import Checkpoints
from cdp.inference.sampler import Chain


@pytest.mark.parametrize(
    "kind,policy,scaled,missing,new_leaf",
    [
        ("binary", "validated", False, True, "prior"),
        ("binary", "validated", False, True, "conditional"),
        ("binary", "matlab", False, True, "prior"),
        ("continuous", "validated", False, False, "prior"),
        ("continuous", "validated", False, False, "conditional"),
        ("continuous", "matlab", False, False, "prior"),
        ("continuous", "validated", True, True, "prior"),
        ("continuous", "validated", True, True, "conditional"),
    ],
)
def test_compiled_chain(inputs, cfg, kind, policy, scaled, missing, new_leaf, tmp_path):
    pytest.importorskip("numba")
    if missing:
        inputs["X"][::5] = np.nan
    cfg = replace(
        cfg,
        outcome_type=kind,
        new_leaf=new_leaf,
        policy=policy,
        continuous_prior="scaled" if scaled else "independent",
        n_iterations=24,
        n_auxiliary=3,
        mh_steps=2,
    )
    data = prepare_data(**inputs, config=cfg)
    prior = Priors.estimate(data, cfg)
    reference = Chain.create(data, cfg, prior, 0).run()
    fast = replace(cfg, backend="numba")
    store = Checkpoints(tmp_path, interval=6, resume=True)
    chain = Chain.create(data, fast, prior, 0)
    chain.run(until=12, callback=store)
    resumed = Chain.create(data, fast, prior, 0)
    store.restore(resumed)
    resumed.run()
    for key, value in reference.state.arrays().items():
        np.testing.assert_allclose(
            value, getattr(resumed.state, key), atol=1e-12, rtol=1e-12, err_msg=key
        )
    np.testing.assert_array_equal(reference.acceptance, resumed.acceptance)
    np.testing.assert_allclose(reference.trace, resumed.trace, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(reference.effects, resumed.effects, atol=1e-12, rtol=1e-12)
    assert reference.rng.bit_generator.state == resumed.rng.bit_generator.state
