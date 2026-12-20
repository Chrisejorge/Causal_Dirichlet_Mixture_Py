"""Optional changes of parent for whole treatment or covariate clusters."""

import numpy as np
from scipy.special import gammaln

from cdp.distributions.base import categorical
from cdp.distributions.gaussian import coefficient_conditional

from .state import reparent


def marginal_loglikelihood(design, y, center, sigma2, cfg):
    """Log p(y | A, sigma2), integrating beta via a coefficient-space Cholesky factor."""
    v = cfg.beta_variance * (sigma2 if cfg.scaled else 1.0)
    return _integrated(design, y, center, v, sigma2)


def _integrated(design, y, center, v, sigma2):
    if not len(y):
        return 0.0
    fit = coefficient_conditional(design, y, center, v, sigma2)
    residual = y - design @ fit.mean
    offset = fit.mean - center
    quadratic = (residual @ residual) / sigma2 + (offset @ offset) / v
    logdet = (
        len(y) * np.log(2 * np.pi * sigma2)
        + len(center) * np.log(v)
        + 2 * np.log(np.diag(fit.chol_precision)).sum()
    )
    return -0.5 * (logdet + quadratic)


def parent_log_mass(counts, group_size, alpha_theta, alpha_psi, m):
    """Log EPPF factors at two successive levels, followed by m new-parent choices."""

    # Within a fixed psi partition every term except the following root factors cancels.
    def root(size):
        return gammaln(size) - gammaln(size + alpha_psi)

    occupied = root(counts + group_size) - root(counts)
    new = np.log(alpha_theta) + gammaln(alpha_psi) + root(group_size) - np.log(m)
    return np.concatenate((occupied, np.full(m, new)))


def move_parent(state, design, y, center, cfg, rng):
    """Move one whole psi. Immediately draw all betas before using them again.

    During this transition theta consists of its variance alone. Integrating
    the slopes lets a group choose a parent that did not previously fit it.
    """
    child = rng.choice(state.active(1))
    old = state.parent[0, child]
    rows = state.z[:, 1] == child
    size = state.counts[1, child]
    singleton = state.counts[0, old] == size
    roots = state.active(0)
    if singleton:
        roots = roots[roots != old]
    remaining = state.counts[0, roots] - (roots == old) * size
    m = cfg.n_auxiliary
    variances = cfg.sigma_scale / rng.gamma(cfg.sigma_shape, size=m)
    if singleton:
        variances[0] = state.sigma2[old]
    weights = parent_log_mass(remaining, size, state.alpha[0], state.alpha[1], m)

    def log_density(selected, variance):
        return marginal_loglikelihood(design[selected], y[selected], center, variance, cfg)

    for pos, j in enumerate(roots):
        others = (state.z[:, 0] == j) & ~rows
        weights[pos] += log_density(others | rows, state.sigma2[j]) - log_density(
            others, state.sigma2[j]
        )
    for pos, variance in enumerate(variances):
        weights[len(roots) + pos] += log_density(rows, variance)
    choice = categorical(weights, rng)
    if choice < len(roots):
        reparent(state, child, roots[choice])
    else:
        root = reparent(state, child, None)
        state.sigma2[root] = variances[choice - len(roots)]


def treatment_weights(logits, rng):
    """Draw independent PG(1, logit) variables, discarded after changing parents."""
    try:
        from polyagamma import random_polyagamma
    except ImportError as error:
        raise ImportError(
            "treatment_move_interval requires causal-dirichlet-mixture[blocks]"
        ) from error

    values = random_polyagamma(1.0, logits, method="devroye", random_state=rng)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise FloatingPointError("Invalid Pólya–Gamma weights")
    return values


def treatment_log_masses(parents, leaves, selected, design, t, weights, center, variance, alpha):
    """Integrate the treatment coefficients after whitening the augmented logistic law.

    Row arrays are local to one outcome group. Parent and leaf IDs are global.
    The product of omitted normalizations is constant over these partitions.
    """
    group = leaves == selected
    others = ~group
    siblings, counts = np.unique(parents[others], return_counts=True)
    scores = parent_log_mass(counts, group.sum(), *alpha, 1)
    root = np.sqrt(weights)
    x = design * root[:, None]
    y = (t - 0.5) / root

    def score(rows):
        return _integrated(x[rows], y[rows], center, variance, 1.0)

    for k, node in enumerate(siblings):
        rows = (parents == node) & others
        scores[k] += score(rows | group) - score(rows)
    scores[-1] += score(group)
    return siblings, scores, x, y


def move_treatment(state, design, t, center, cfg, rng):
    """Move one omega within its theta. Refresh all affected gammas in the same block."""
    leaf = rng.choice(state.active(2))
    old = state.parent[1, leaf]
    rows = state.z[:, 0] == state.parent[0, old]
    parents, leaves = state.z[rows, 1:].T
    logits = np.einsum("ij,ij->i", design[rows], state.gamma[parents])
    weights = treatment_weights(logits, rng)
    siblings, scores, x, y = treatment_log_masses(
        parents,
        leaves,
        leaf,
        design[rows],
        t[rows],
        weights,
        center,
        cfg.gamma_variance,
        state.alpha[1:],
    )
    index = categorical(scores, rng)
    target = None if index == len(siblings) else siblings[index]
    reparent(state, leaf, target, depth=1)
    updated = state.z[rows, 1]
    for node in np.unique(updated):
        subset = updated == node
        fit = coefficient_conditional(x[subset], y[subset], center, cfg.gamma_variance)
        state.gamma[node] = fit.draw(rng)
