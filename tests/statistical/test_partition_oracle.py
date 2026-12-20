"""Independent enumeration of the nested partition posterior for four subjects."""

from dataclasses import replace
from functools import cache
from itertools import product
from math import factorial, gamma, prod

import numpy as np
import pytest
from scipy.special import beta, expit, log_expit, roots_hermitenorm, roots_laguerre

from cdp.clustering.assignment import sweep
from cdp.data.preprocessing import prepare_data
from cdp.distributions.priors import Priors
from cdp.effects.integration import (
    Mixture,
    PriorDraws,
    conditional_means,
    log_outcome_weights,
    log_x_density,
)
from cdp.inference.gibbs import initialize, update_parameters
from cdp.inference.sampler import Chain


def partitions(subjects):
    """Add the smallest element to each existing block, then to its own new block."""
    if not subjects:
        yield ()
        return
    first = subjects[:1]
    for blocks in partitions(subjects[1:]):
        for j, block in enumerate(blocks):
            yield (*blocks[:j], first + block, *blocks[j + 1 :])
        yield (first, *blocks)


def partition_prob(blocks, alpha):
    n = sum(map(len, blocks))
    return (
        gamma(alpha)
        / gamma(alpha + n)
        * alpha ** len(blocks)
        * np.prod([factorial(len(block) - 1) for block in blocks])
    )


def oracle(t, y, alpha):
    nodes, weights = roots_hermitenorm(40)
    weights = weights / np.sqrt(2 * np.pi)

    @cache
    def outcome(rows):
        probabilities = np.ones((40, 40))
        for i in rows:
            probabilities *= expit((2 * y[i] - 1) * (nodes[:, None] + t[i] * nodes[None, :]))
        return weights @ probabilities @ weights

    @cache
    def treatment(rows):
        probabilities = np.ones(40)
        for i in rows:
            probabilities *= expit((2 * t[i] - 1) * nodes)
        return weights @ probabilities

    def refine(blocks, concentration):
        for splits in product(*(partitions(block) for block in blocks)):
            yield (
                tuple(b for split in splits for b in split),
                np.prod([partition_prob(split, concentration) for split in splits]),
            )

    normalizer = 0.0
    means = np.zeros(6)
    count = 0
    for roots in partitions(tuple(range(len(y)))):
        w1 = partition_prob(roots, alpha[0]) * np.prod([outcome(block) for block in roots])
        for sub, p2 in refine(roots, alpha[1]):
            w2 = p2 * np.prod([treatment(block) for block in sub])
            for leaves, p3 in refine(sub, alpha[2]):
                # Every observed binary X is zero. Integral of (1-p)^n over p in [0,1].
                w3 = p3 * np.prod([1 / (1 + len(block)) for block in leaves])
                w = w1 * w2 * w3
                levels = (roots, sub, leaves)
                normalizer += w
                count += 1
                means += w * np.array(
                    [
                        *(len(g) for g in levels),
                        *(any(0 in b and 1 in b for b in g) for g in levels),
                    ]
                )
    return count, means / normalizer


@pytest.mark.statistical
@pytest.mark.parametrize("new_leaf", ["prior", "conditional"])
def test_exact_partition_oracle(cfg, new_leaf):
    cfg = replace(cfg, new_leaf=new_leaf)
    alpha = (1.4, 0.8, 1.2)
    t = np.array([0.0, 0.0, 1.0, 1.0])
    y = np.array([0.0, 1.0, 1.0, 1.0])
    count, exact = oracle(t, y, alpha)
    cfg = replace(
        cfg, initial_alpha=alpha, beta_variance=1.0, gamma_variance=1.0, mh_scale=1.0, mh_steps=3
    )
    prior = Priors(np.zeros(3), np.zeros(2))
    data = prepare_data(np.zeros((4, 1)), t, y, cfg, [0])
    rng = np.random.default_rng(92811)
    s = initialize(data, prior, cfg, rng)
    observed = np.empty((16000, 6))
    for i in range(len(observed)):
        sweep(s, data, prior, cfg, rng)
        update_parameters(s, data, prior, cfg, rng)
        observed[i, :3] = s.sizes
        observed[i, 3:] = s.z[0] == s.z[1]
        if i % 100 == 0:
            s.validate()
    estimate = observed[1000:].mean(axis=0)
    print("nested partitions", count, "exact", exact, "sampler", estimate)
    assert max(abs(estimate[:3] - exact[:3])) < 0.10
    assert max(abs(estimate[3:] - exact[3:])) < 0.06


def joint_oracle():
    """Sum the two completions of row 4 for the 4-row and 5-row marginal laws."""
    a, wa = roots_laguerre(80)
    u, w = roots_hermitenorm(32)
    w /= np.sqrt(2 * np.pi)

    @cache
    def partition_prior(sizes, child_sizes):
        # Shared concentration. Cancel one power per parent before quadrature.
        f = a ** (len(child_sizes) - len(sizes))
        for size in sizes:
            for i in range(1, size):
                f /= a + i
        return (wa @ f) * prod(factorial(s - 1) for s in child_sizes)

    @cache
    def likelihood(level, block):
        if level == 2:
            r = sum(row[0] for row in block)
            return beta(1 + r, 1 + len(block) - r)
        if level == 1:
            prob = np.ones((len(u), len(u)))
            for x, t, _ in block:
                prob *= expit((2 * t - 1) * (u[:, None] + x * u))
            return w @ prob @ w
        prob = np.ones((len(u),) * 3)
        for x, t, y in block:
            prob *= expit((2 * y - 1) * (u[:, None, None] + t * u[:, None] + x * u))
        return w @ ((prob @ w) @ w)

    def evidence(rows):
        moments = np.zeros(4)

        def descend(level, parents, mass, counts):
            if level == 3:
                moments[:] += mass * np.array([1, *counts])
                return
            parent_sizes = tuple(sorted(map(len, parents)))
            for refinements in product(*(partitions(p) for p in parents)):
                children = tuple(b for blocks in refinements for b in blocks)
                weight = partition_prior(parent_sizes, tuple(sorted(map(len, children))))
                for block in children:
                    weight *= likelihood(level, tuple(sorted(rows[i] for i in block)))
                descend(level + 1, children, mass * weight, [*counts, len(children)])

        descend(0, (tuple(range(len(rows))),), 1.0, [])
        return moments

    cases = list(product(range(2), repeat=3))
    base = [(0, 0, 0), (0, 0, 1), (1, 1, 1)]
    records = [base + [(value, 1, 0)] for value in (0, 1)]
    four = np.array([evidence(rows) for rows in records])
    five = np.array([sum(evidence(rows + [r])[0] for rows in records) for r in cases])
    denominator = four[:, 0].sum()
    return four[:, 1:].sum(axis=0) / denominator, four[1, 0] / denominator, five / denominator


def joint_from_fit(chain):
    # The zero-centered priors give exactly 1/2 by logistic symmetry.
    x = np.array([[0.0], [1.0]])
    mix = Mixture.fitted(chain.state)
    priors = PriorDraws(np.zeros((1, 3)), np.zeros((1, 2)))
    positive = np.exp(conditional_means(x, mix, priors, chain.config))
    log_x = log_x_density(x, mix, chain.config)
    joint = np.empty((2, 2, 2))
    for t in (0, 1):
        eta = mix.gamma[:, 0] + x * mix.gamma[:, 1]
        log_t = np.column_stack((log_expit((2 * t - 1) * eta), np.full(2, -np.log(2.0))))
        w = log_outcome_weights(mix.table, len(mix.beta), log_x, log_t)
        mass = np.exp(w).sum(axis=1)
        joint[:, t, 1] = mass * positive[:, t]
        joint[:, t, 0] = mass - joint[:, t, 1]
    return joint.ravel()


@pytest.mark.statistical
@pytest.mark.parametrize(
    "new_leaf,treatment_interval",
    [("prior", 0), ("conditional", 0), pytest.param("conditional", 2, id="treatment-block")],
)
def test_joint_missing_predictive(cfg, new_leaf, treatment_interval):
    if treatment_interval:
        pytest.importorskip("polyagamma")
    cfg = replace(cfg, new_leaf=new_leaf, treatment_move_interval=treatment_interval)
    counts, imputed, predictive = joint_oracle()
    print(
        "four-row posterior counts",
        counts,
        "P(X4=1)",
        imputed,
        "predictive",
        predictive,
        flush=True,
    )
    np.testing.assert_allclose(predictive.sum(), 1, atol=1e-9, rtol=0)
    cfg = replace(
        cfg,
        n_iterations=22000,
        burn_in=2000,
        random_state=48930,
        n_auxiliary=3,
        beta_variance=1.0,
        gamma_variance=1.0,
        mh_steps=4,
        mh_scale=1.0,
        effect_interval=22000,
        check_every=100,
    )
    data = prepare_data([[0], [0], [1], [np.nan]], [0, 0, 1, 1], [0, 1, 1, 0], cfg, [0])
    chain = Chain.create(data, cfg, Priors(np.zeros(3), np.zeros(2)), 0)
    draws = []

    def collect(c):
        if c.iteration > cfg.burn_in and c.iteration % 10 == 0:
            draws.append(joint_from_fit(c))

    chain.run(callback=collect)
    observed = chain.trace[cfg.burn_in :, 1:4].mean(axis=0)
    probability = chain.imputed_sum[0] / (cfg.n_iterations - cfg.burn_in)
    fitted = np.mean(draws, axis=0)
    print("fit counts", observed, "P(X4=1)", probability, "predictive", fitted)
    np.testing.assert_allclose(observed, counts, rtol=0, atol=0.10)
    assert abs(probability - imputed) < 0.04
    np.testing.assert_allclose(fitted, predictive, rtol=0, atol=0.02)


def gaussian_oracle(x, t, y, center, cfg):
    """Marginals in observation space. No regression-update or leaf code from CDP."""
    from scipy.integrate import quad_vec
    from scipy.stats import gamma as gamma_distribution
    from scipy.stats import multivariate_normal, multivariate_t

    design = np.column_stack([np.ones(len(x)), t, x])
    u, weights = roots_hermitenorm(32)
    weights /= np.sqrt(2 * np.pi)
    slopes = np.column_stack([a.ravel() for a in np.meshgrid(u, u, u, indexing="ij")])
    logits = center.gamma + np.sqrt(cfg.gamma_variance) * slopes
    odds = np.delete(design, 1, axis=1) @ logits.T
    observed = expit((2 * t - 1)[:, None] * odds)
    quadrature = np.einsum("i,j,k->ijk", weights, weights, weights).ravel()

    @cache
    def treatment(rows):
        return observed[list(rows)].prod(axis=0) @ quadrature

    @cache
    def covariates(rows):
        b, z = x[list(rows)].T
        n = len(b)
        binary = beta(cfg.a0 + b.sum(), cfg.b0 + n - b.sum()) / beta(cfg.a0, cfg.b0)
        scale = cfg.tau0**2 * (np.eye(n) + np.ones((n, n)) / cfg.c0)
        return binary * multivariate_t.pdf(z, loc=np.full(n, cfg.mu0), shape=scale, df=cfg.nu0)

    @cache
    def response(rows):
        a = design[list(rows)]
        residual = y[list(rows)] - a @ center.beta
        eye = np.eye(len(rows))
        precision_prior = gamma_distribution(cfg.sigma_shape, scale=1 / cfg.sigma_scale)

        def integrand(u):
            variance = cfg.beta_variance / (u if cfg.scaled else 1)
            covariance = eye / u + variance * (a @ a.T)
            # Joint Gaussian conditioning on the responses predicts the latent slope.
            slope_cross_cov = variance * a[:, 1]
            gain = np.linalg.solve(covariance, slope_cross_cov)
            mean = center.beta[1] + gain @ residual
            posterior_second = mean**2 + variance - gain @ slope_cross_cov
            mass = multivariate_normal.pdf(residual, cov=covariance) * precision_prior.pdf(u)
            return mass * np.array([1.0, mean, posterior_second, u])

        moments, error = quad_vec(integrand, 0, np.inf, epsabs=1e-12, epsrel=1e-10)
        assert error < 1e-9
        return moments

    def splits(parents, concentration):
        for children in product(*(partitions(group) for group in parents)):
            mass = prod(partition_prob(groups, concentration) for groups in children)
            yield tuple(block for groups in children for block in groups), mass

    cumulative = np.zeros(7)
    count = 0
    a, b, c = cfg.initial_alpha
    for roots in partitions(tuple(range(len(y)))):
        mass_y = partition_prob(roots, a) * prod(response(rows)[0] for rows in roots)
        moments = response(next(rows for rows in roots if 0 in rows))
        for subs, w2 in splits(roots, b):
            mass_t = w2 * prod(treatment(rows) for rows in subs)
            for leaves, w3 in splits(subs, c):
                mass_x = w3 * prod(covariates(rows) for rows in leaves)
                cumulative += (
                    mass_y
                    * mass_t
                    * mass_x
                    * np.r_[1, len(roots), len(subs), len(leaves), moments[1:] / moments[0]]
                )
                count += 1
    assert count == 154
    return cumulative[1:] / cumulative[0]


@pytest.mark.statistical
@pytest.mark.parametrize("law,new_leaf", [("independent", "prior"), ("scaled", "conditional")])
@pytest.mark.parametrize(
    "interval,treatment_interval", [(0, 0), (3, 0), pytest.param(3, 2, id="treatment-block")]
)
def test_mixed_gaussian_posterior(cfg, law, new_leaf, interval, treatment_interval):
    if treatment_interval:
        pytest.importorskip("polyagamma")
    x = np.array([[0.0, -0.7], [0.0, 0.5], [1.0, -0.3], [1.0, 1.0]])
    t = np.array([0.0, 1.0, 0.0, 1.0])
    y = np.array([-0.9, 0.6, 0.1, 1.4])
    center = Priors(np.array([0.2, 0.4, -0.2, 0.3]), np.array([-0.2, 0.5, -0.1]))
    cfg = replace(
        cfg,
        outcome_type="continuous",
        standardize=False,
        initial_alpha=(1.2, 0.9, 0.7),
        beta_variance=1.7,
        gamma_variance=0.8,
        sigma_shape=2.5,
        sigma_scale=1.2,
        a0=1.3,
        b0=0.7,
        nu0=4,
        tau0=1.2,
        c0=1.2,
        mu0=0.25,
        n_auxiliary=3,
        mh_steps=3,
        mh_scale=1.0,
        new_leaf=new_leaf,
        continuous_prior=law,
        parent_move_interval=interval,
        treatment_move_interval=treatment_interval,
    )
    exact = gaussian_oracle(x, t, y, center, cfg)
    data = prepare_data(x, t, y, cfg, [0])
    rng = np.random.default_rng(17333)
    state = initialize(data, center, cfg, rng)
    observed = np.empty((16000, 6))
    for i in range(len(observed)):
        sweep(state, data, center, cfg, rng)
        update_parameters(state, data, center, cfg, rng, iteration=i + 1)
        root = state.z[0, 0]
        slope = state.beta[root, 1]
        observed[i] = (*state.sizes, slope, slope**2, 1 / state.sigma2[root])
        if i % 100 == 0:
            state.validate()
    estimate = observed[1000:].mean(axis=0)
    print(
        "Gaussian",
        law,
        "intervals",
        interval,
        treatment_interval,
        "exact",
        exact,
        "sampler",
        estimate,
        flush=True,
    )
    assert np.all(np.abs(estimate - exact) < [0.10, 0.10, 0.10, 0.08, 0.15, 0.10])
