"""Recalculate controlled policy contrasts without executing or modifying the MATLAB source."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import expit, roots_hermitenorm, softmax

from cdp import ModelConfig
from cdp.clustering.assignment import path_table, propose
from cdp.clustering.concentration import root_parameters
from cdp.clustering.state import ClusterState
from cdp.data.preprocessing import prepare_data
from cdp.distributions.bernoulli import logistic_logpmf
from cdp.distributions.gaussian import coefficient_conditional, draw_continuous_leaf
from cdp.distributions.priors import Priors
from cdp.effects.integration import log_outcome_weights
from cdp.experiments.configuration import load_config
from cdp.experiments.datasets import load_inputs, reference_record, scenario1_mask
from cdp.experiments.storage import storage_root, unique_id, write_json
from cdp.inference.imputation import binary_probability


def weights(counts, multiply):
    # Two roots each with one occupied child and leaf. X=1, T=1.
    n = np.asarray(counts)
    parent = np.arange(2)
    table = path_table(n, n, n, parent, parent, np.ones(3), multiply=multiply)
    lx = np.log([[0.6, 0.2, 0.3]])
    lt = np.log([[0.8, 0.3, 0.5]])
    scores = log_outcome_weights(table, 2, lx, lt)
    actual = float(softmax(scores[0]) @ [0.9, 0.1, 0.5])
    expected = []
    for k, p, t in zip(n, (0.6, 0.2), (0.8, 0.3), strict=True):
        density = 0.3 / (k + 1) + p * k * ((k + 1) if multiply else 1 / (k + 1))
        expected.append(k * (0.15 + k * t * density) / (k + 1))
    expected.append(0.15)
    np.testing.assert_allclose(
        actual, np.dot(expected, [0.9, 0.1, 0.5]) / sum(expected), atol=1e-12
    )
    return actual


def conditional_continuous(include_treatment):
    def f(x):
        return np.exp(-x * x / 2) * expit(0.5 * x) * (expit(1.25 * x) if include_treatment else 1.0)

    return quad(lambda x: x * f(x), -np.inf, np.inf)[0] / quad(f, -np.inf, np.inf)[0]


def leakage(home):
    root = Path(__file__).resolve().parents[1]
    seed = load_config(root / "configs/experiments/validation_scenario1_mar.yaml").settings(100, 1)[
        "mask_seed"
    ]
    inputs = load_inputs(home / "datasets", reference_record(home, "scen1", 100, 1))
    mask = scenario1_mask(inputs, np.random.default_rng(seed))
    cfg = ModelConfig()
    legacy = replace(cfg, policy="matlab")
    safe = prepare_data(**inputs, config=cfg, binary_covariates=[0, 1], missing_mask=mask)
    source = prepare_data(
        **inputs, config=legacy, binary_covariates=[0, 1], _simulated_reference_mask=mask
    )
    safe_prior = Priors.estimate(safe, cfg)
    source_prior = Priors.estimate(source, legacy)
    changed = inputs["X"].copy()
    changed[mask] = -7712.0
    hidden = prepare_data(
        **{**inputs, "X": changed}, config=cfg, binary_covariates=[0, 1], missing_mask=mask
    )
    assert safe.checksum() == hidden.checksum()
    return dict(
        dataset="scen1_n100_run_ID1",
        mask_seed=seed,
        n_missing=int(mask.sum()),
        observed_center=safe.center.tolist(),
        leaky_center=source.center.tolist(),
        beta_distance=float(np.linalg.norm(safe_prior.beta - source_prior.beta)),
        gamma_distance=float(np.linalg.norm(safe_prior.gamma - source_prior.gamma)),
        hidden_perturbation_invariant=True,
    )


def singletons():
    """Follow an emptied path and record draws for a one-row continuous leaf."""
    cfg = ModelConfig(n_auxiliary=1)
    data = prepare_data([[1.0, 3.0], [0.0, 0.0]], [1, 0], [0, 1], cfg)
    state = ClusterState.empty(data, cfg)
    for i in range(2):
        j = state.create(0)
        ell = state.create(1, j)
        h = state.create(2, ell)
        state.add(i, j, ell, h)
    state.mean[0] = (7.0, 8.0)
    state.gamma[0] = (1.0, 2.0, 3.0)
    state.beta[0] = (1.0, 2.0, 3.0, 4.0)
    old, depth = state.remove(0)
    result = {}
    for policy in ("validated", "matlab"):
        c = replace(cfg, policy=policy)
        draws = propose(
            np.random.default_rng(123), state, Priors(np.zeros(4), np.zeros(3)), c, old, depth
        )
        mean, var = draw_continuous_leaf(np.random.default_rng(123), np.array([[1.0, 3.0]]), c)
        kept = [
            np.array_equal(a, b)
            for a, b in (
                (draws.beta[0], state.beta[0]),
                (draws.gamma[-1], state.gamma[0]),
                (draws.mean[-1], state.mean[0]),
            )
        ]
        assert kept == [not c.matlab] * 3
        result[policy] = dict(
            retained_parameters=kept, mean_draw=mean.tolist(), variance_draw=var.tolist()
        )
    return result


def adjusted_reference(home):
    """Descriptive OLS checks on all valid Scenario 3 datasets independent of CDP."""
    rows = []
    for n in (250, 1000, 3000):
        for rep in range(1, 11):
            record = reference_record(home, "scen3", n, rep)
            if not record["valid"]:
                rows.append(dict(id=record["dataset_id"], excluded=record["errors"]))
                continue
            inputs = load_inputs(home / "datasets", record)
            x, t, y = (inputs[name] for name in ("X", "treatment", "outcome"))
            design = np.column_stack((np.ones(n), t, x))
            beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
            controls = design[:, np.arange(design.shape[1]) != 1]
            residual = t - controls @ np.linalg.lstsq(controls, t, rcond=None)[0]
            np.testing.assert_allclose(
                beta[1], residual @ y / (residual @ residual), atol=1e-9, rtol=0
            )
            rows.append(
                dict(
                    id=record["dataset_id"],
                    n=n,
                    replicate=rep,
                    rank=int(rank),
                    n_treated=int(t.sum()),
                    adjusted=beta[1],
                    raw=y[t == 1].mean() - y[t == 0].mean(),
                )
            )
    return rows


def population_effects(home):
    """Thesis Sim-1 and Sim-7, separately from targets stored with original files."""

    def normal_average(f):
        return quad(
            lambda z: f(z) * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi),
            -np.inf,
            np.inf,
            epsabs=1.0e-13,
            epsrel=1.0e-13,
        )[0]

    nodes, weights = roots_hermitenorm(48)
    weights /= np.sqrt(2 * np.pi)
    means = []
    alt = []
    for t in (0, 1):
        integral = direct = alternative = 0.0
        for x1 in (0, 1):
            p2 = expit(0.3 + 0.2 * x1)
            for x2 in (0, 1):
                mass = (0.2 if x1 else 0.8) * (p2 if x2 else 1 - p2)
                shift = -1.0 + 0.78 * t - 0.1 * x1 - 1.05 * x2
                integral += mass * normal_average(
                    lambda z, a=shift: expit(a + np.sqrt(1 + 0.65**2) * z)
                )
                x3 = x1 - x2 + nodes[:, None]
                x4 = 1 + 0.5 * x1 + 0.2 * x2 - 0.3 * x3 + 2 * nodes
                y = expit(-0.5 + 0.78 * t - 0.5 * x1 - 0.3 * x2 + 0.5 * x3 - 0.5 * x4)
                direct += mass * (weights @ y @ weights)
                # Post hoc diagnostic motivated by X2 frequencies in the source files.
                prob = 0.3 + 0.2 * x1
                alternative += (
                    (0.2 if x1 else 0.8) * (prob if x2 else 1 - prob) * (weights @ y @ weights)
                )
        np.testing.assert_allclose(integral, direct, atol=1.0e-8, rtol=0)
        means.append(integral)
        alt.append(alternative)
    p = normal_average(lambda z: expit(6 - 12 * z))
    ate = 0.4 + 1.6 * p

    def mixture(z):
        w = softmax([-2 * (z + 1) ** 2, -2 * (z - 2) ** 2])
        return 2 * w[0] + 0.4 * w[1]

    np.testing.assert_allclose(ate, normal_average(mixture), atol=1.0e-10, rtol=0)
    x = np.vstack(
        [
            load_inputs(home / "datasets", reference_record(home, "scen1", n, i))["X"]
            for n in (50, 100, 250, 1000)
            for i in range(1, 11)
        ]
    )
    rates = []
    for x1 in (0, 1):
        values = x[x[:, 0] == x1, 1]
        rates.append(
            dict(
                x1=x1,
                n=len(values),
                x2_ones=int(values.sum()),
                rate=values.mean(),
                thesis=expit(0.3 + 0.2 * x1),
                direct_hypothesis=0.3 + 0.2 * x1,
            )
        )
    logit = -0.5 + x @ np.array([-0.5, -0.3, 0.5, -0.5])
    pooled = [expit(logit + 0.78 * t).mean() for t in (0, 1)]

    def stats(m):
        return dict(control=m[0], treated=m[1], rd=m[1] - m[0], rr=m[1] / m[0])

    return dict(
        sim1=stats(means),
        x2_by_x1=rates,
        direct_probability_hypothesis=stats(alt),
        outcome_formula_at_supplied_x=stats(pooled),
        sim7=dict(mixture_weight=p, ate=ate),
    )


def audit(home):
    truth = binary_probability(0.4, np.log(0.8), np.log(0.2), np.log(0.25), np.log(0.75))
    thesis = binary_probability(0.4, np.log(0.8), np.log(0.2))
    legacy = binary_probability(0.4, np.log(0.2), np.log(0.8))
    np.testing.assert_allclose([truth, thesis, legacy], [1 / 3, 1 / 7, 8 / 11])
    independent = coefficient_conditional(
        np.ones((2, 1)), np.array([1.0, 3.0]), np.zeros(1), 4.0, 4.0
    )
    integrated = coefficient_conditional(np.ones((2, 1)), np.array([1.0, 3.0]), np.zeros(1), 4.0)
    # Sample one group of ten new predictive observations repeatedly, X ~ Bernoulli(pi).
    rng = np.random.default_rng(1647)
    simulated = {}
    for name, size in (("independent", (50000, 10)), ("shared", (50000, 1))):
        pi = rng.beta(1.0, 1.0, size=size)
        simulated[name] = float(np.var((rng.random((50000, 10)) < pi).mean(axis=1)))
    return dict(
        prediction=dict(
            fitted_divide=weights([2, 1], False),
            fitted_multiply=weights([2, 1], True),
            simulated_divide=weights([4, 5], False),
            simulated_multiply=weights([4, 5], True),
            prior_group_mean_variance=simulated,
        ),
        imputation=dict(
            binary_full=truth,
            binary_y_only=thesis,
            binary_positive_only=legacy,
            continuous_full=conditional_continuous(True),
            continuous_y_only=conditional_continuous(False),
            second_given_updated_first=0.9 / (0.9 + 0.75),
            second_given_stale_first=0.75 / (0.75 + 0.5),
        ),
        initialization=leakage(home),
        thesis=population_effects(home),
        singletons=singletons(),
        scenario3_ols=adjusted_reference(home),
        regression=dict(
            independent_mean=independent.mean[0],
            independent_variance=1 / independent.chol_precision[0, 0] ** 2,
            scaled_mean=integrated.mean[0],
            scaled_variance=4 / integrated.chol_precision[0, 0] ** 2,
            source_variance=1 / integrated.chol_precision[0, 0] ** 2,
        ),
        concentration=dict(
            validated=root_parameters(np.exp(-1), 2, 2, 1, 2)[2],
            source=root_parameters(np.exp(-1), 2, 2, 1, 2, True)[2],
        ),
        observed_y_zero_logit_1000=dict(
            validated=float(logistic_logpmf(0, 1000.0)),
            source=float(logistic_logpmf(0, 1000.0, True)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    home = storage_root()
    file = args.output or home / "comparisons" / unique_id("audit") / "controlled.json"
    write_json(file, audit(home))
    print(file.read_text())
    print(file)
