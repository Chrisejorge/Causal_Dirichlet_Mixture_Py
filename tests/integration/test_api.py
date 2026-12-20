from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cdp import CausalDirichletMixture


@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_fit_and_load(kind, inputs, cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = replace(cfg, n_chains=2, outcome_type=kind)
    inputs["X"] = pd.DataFrame(inputs["X"], columns=["a", "b"])
    inputs["binary_covariates"] = ["a"]
    inputs["X"].iloc[:3, :] = np.nan
    if not config.binary:
        inputs["outcome"] = inputs["treatment"] + np.arange(24) / 24
    model = CausalDirichletMixture(**config.to_dict())
    with pytest.raises(RuntimeError):
        model.summary()
    assert model.fit(**inputs) is model
    assert not list(tmp_path.iterdir())
    posterior = model.posterior_samples
    assert posterior["ate"].shape == (2, 8)
    np.testing.assert_allclose(posterior["ate"], posterior["treated"] - posterior["control"])
    assert not np.array_equal(*posterior["ate"])
    assert model.result_.imputation_mean.shape == (2, 6)
    assert model.result_.missing_indices.tolist() == [[i, j] for i in range(3) for j in range(2)]
    assert model.result_.warnings
    assert model.estimate_ate()["rhat"] > 0
    if kind == "binary":
        assert model.estimate_ate() == model.estimate_risk_difference()
        assert model.estimate_relative_risk()["mean"] > 0
        np.testing.assert_allclose(
            posterior["relative_risk"], posterior["treated"] / posterior["control"]
        )
    else:
        with pytest.raises(ValueError):
            model.estimate_relative_risk()
        with pytest.raises(ValueError):
            model.estimate_risk_difference()
    model.save("result")
    loaded = CausalDirichletMixture.load("result")
    pd.testing.assert_frame_equal(model.summary(), loaded.summary())
    assert model.result_.info == loaded.result_.info
    assert np.array_equal(loaded.result_.trace, model.result_.trace)
    fig = loaded.plot_diagnostics()
    fig.savefig("fit.png")
    assert (tmp_path / "fit.png").stat().st_size > 10000
    from matplotlib import pyplot as plt

    plt.close(fig)


@pytest.mark.parametrize("n_binary", [0, 1])
def test_one_column_and_stream_isolation(inputs, cfg, n_binary):
    inputs["X"] = inputs["X"][:, :1]
    inputs["binary_covariates"] = list(range(n_binary))
    a = CausalDirichletMixture(**cfg.to_dict()).fit(**inputs)
    b = CausalDirichletMixture(
        **replace(cfg, effect_interval=3, n_prior_draws=16, n_predictive=17).to_dict()
    ).fit(**inputs)
    c = CausalDirichletMixture(**cfg.to_dict()).fit(**inputs)
    np.testing.assert_array_equal(a.result_.trace, b.result_.trace)
    np.testing.assert_array_equal(a.result_.effects, c.result_.effects)
    assert a.estimate_ate()["rhat"] is None
    assert len(b.posterior_samples["ate"][0]) == 3


@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_small_and_rank_deficient_designs(kind):
    """Exercise 36 combinations per outcome, including fully unobserved rows."""
    from importlib.util import find_spec
    from itertools import product

    for n, leaf, method, shape in product(
        (2, 7, 12), ("prior", "conditional"), ("ward", "kmeans"), ("binary", "mixed", "continuous")
    ):
        p = 3 if n == 2 else n + 2
        rng = np.random.default_rng(808 + n)
        x = rng.normal(size=(n, p))
        binary = {"binary": list(range(p)), "mixed": list(range(1, p, 2)), "continuous": []}[shape]
        x[:, binary] = x[:, binary] > 0
        x[:, 0] = 1
        mask = rng.random((n, p)) < 0.52
        mask[0] = False
        mask[1] = True
        t = np.arange(n) % 2
        y = t if n > 2 else np.zeros(n)
        fit = CausalDirichletMixture(
            kind,
            n_iterations=6,
            burn_in=2,
            n_chains=2,
            n_auxiliary=1,
            n_predictive=12,
            n_prior_draws=8,
            initialization=method,
            initial_clusters=(4, 3, 2),
            standardize=n != 7,
            new_leaf=leaf,
            random_state=328,
            check_every=1,
            treatment_move_interval=int(find_spec("polyagamma") is not None),
            parent_move_interval=int(kind == "continuous"),
        ).fit(x, t, y, binary, missing_mask=mask)
        result = fit.result_
        assert np.isfinite(result.trace).all() and np.isfinite(result.effects).all()
        assert len(fit.summary()) == (11 if kind == "binary" else 10)
        rows, cols = result.missing_indices.T
        np.testing.assert_array_equal(np.sort(rows * p + cols), np.flatnonzero(mask))
        binary_means = result.imputation_mean[:, np.isin(cols, binary)]
        assert ((0 <= binary_means) & (binary_means <= 1)).all()
