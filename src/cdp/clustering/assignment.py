"""Four disjoint nested-CRP branches and paired Neal-8 proposals."""

from typing import NamedTuple

import numpy as np

from cdp.distributions.base import categorical
from cdp.distributions.gaussian import normal_logpdf
from cdp.distributions.priors import conditional_leaves, draw_omega, draw_psi, draw_theta

from .state import add, create, remove


class Paths(NamedTuple):
    """Local indices into occupied parameters followed by auxiliary parameters."""

    theta: np.ndarray
    psi: np.ndarray
    mass: np.ndarray
    # Leaf indices are exactly arange(len(mass)).


def active_nodes(state):
    k, r, s = state.sizes
    return state.slots[0, :k], state.slots[1, :r], state.slots[2, :s]


def paths(state, m=1):
    """Existing leaves, new omega per psi, new psi per theta, then new theta."""
    j, ell, h = active_nodes(state)
    parent_l = state.positions[0, state.parent[0, ell]]
    parent_h = state.positions[1, state.parent[1, h]]
    nj = state.counts[0, j]
    nl = state.counts[1, ell]
    nh = state.counts[2, h]
    return path_table(nj, nl, nh, parent_l, parent_h, state.alpha, m)


def path_table(nj, nl, nh, parent_l, parent_h, alpha, m=1, multiply=False):
    """Each index is local to its level. Multiplication is for the MATLAB audit only."""
    a, b, c = alpha
    root = nj / (nj + b)
    child = root[parent_l] * nl / (nl + c)
    leaf = child[parent_h] * nh
    if multiply:
        leaf *= (nl[parent_h] + c) ** 2
    mass = np.concatenate(
        (leaf, np.repeat(child * (c / m), m), np.repeat(root * (b / m), m), np.full(m, a / m))
    )
    # The common denominator cancels for reassignment, but matters for prediction.
    mass /= nj.sum() + a
    psi = np.concatenate(
        (parent_h, np.repeat(np.arange(len(nl)), m), len(nl) + np.arange((len(nj) + 1) * m))
    )
    theta = np.concatenate(
        (
            parent_l[parent_h],
            np.repeat(parent_l, m),
            np.repeat(np.arange(len(nj)), m),
            len(nj) + np.arange(m),
        )
    )
    return Paths(theta, psi, mass)


class Proposals(NamedTuple):
    beta: np.ndarray
    sigma2: np.ndarray
    gamma: np.ndarray
    pi: np.ndarray
    mean: np.ndarray
    variance: np.ndarray

    @classmethod
    def draw(cls, rng, state, prior, cfg, old, first_empty):
        return propose(rng, state, prior, cfg, old, first_empty)


def propose(rng, state, prior, cfg, old, first_empty, leaves=None, i=0):
    k, r, _ = state.sizes
    m = cfg.n_auxiliary
    beta, sigma2 = draw_theta(rng, cfg, prior, m)
    gamma = draw_psi(rng, cfg, prior, m * (k + 1))
    if leaves is None:
        pi, mean, var = draw_omega(
            rng, cfg, state.pi.shape[1], state.mean.shape[1], m * (r + k + 1)
        )
    else:
        pi = leaves.pi[i : i + 1]
        mean = leaves.mean[i : i + 1]
        var = leaves.variance[i : i + 1]
    result = Proposals(beta, sigma2, gamma, pi, mean, var)
    if first_empty < 3 and not cfg.matlab:
        retain(result, state, old, first_empty, m, leaves is None)
    return result


def retain(aux, state, old, first_empty, m, keep_leaf=True):
    """One slot contains the entire old suffix under its surviving parent."""
    j, ell, h = old
    k, r, _ = state.sizes
    if first_empty == 0:
        aux.beta[0] = state.beta[j]
        aux.sigma2[0] = state.sigma2[j]
        aux.gamma[k * m] = state.gamma[ell]
        offset = (r + k) * m
    elif first_empty == 1:
        index = state.positions[0, j]
        aux.gamma[index * m] = state.gamma[ell]
        offset = (r + index) * m
    else:
        offset = state.positions[1, ell] * m
    if not keep_leaf:
        # In this block the old singleton omega is marginalized on removal.
        return
    aux.pi[offset] = state.pi[h]
    aux.mean[offset] = state.mean[h]
    aux.variance[offset] = state.variance[h]


def binary_score(value, logit, matlab):
    # Signed log-sigmoid expressed with ufuncs supported by both backends.
    if matlab:
        p = np.exp(-np.logaddexp(0.0, -logit))
        return np.log(np.where(value == 1, p, 1 - p) + np.finfo(np.float64).eps)
    return -np.logaddexp(0.0, (1 - 2 * value) * logit)


def leaf_binary_score(x, pi, matlab):
    if matlab:
        return np.log(np.where(x == 1, pi, 1 - pi) + np.finfo(np.float64).eps)
    return np.where(x == 1, np.log(pi), np.log1p(-pi))


def assignment_log_masses(state, table, aux, x, t, y, cfg, base_logpdf=None):
    j, ell, h = active_nodes(state)
    beta = np.vstack((state.beta[j], aux.beta))
    gamma = np.vstack((state.gamma[ell], aux.gamma))
    design = np.empty(len(x) + 2)
    design[0] = 1.0
    design[1] = t
    design[2:] = x
    eta = beta @ design
    if cfg.binary:
        outcome = binary_score(y, eta, cfg.matlab)
    else:
        outcome = normal_logpdf(y, eta, np.concatenate((state.sigma2[j], aux.sigma2)))
    design[1] = 1.0
    treatment = binary_score(t, gamma @ design[1:], cfg.matlab)
    score = np.log(table.mass) + outcome[table.theta] + treatment[table.psi]
    p = state.pi.shape[1]
    terms = score
    if base_logpdf is not None:
        score[len(h) :] += base_logpdf
        terms = score[: len(h)]
    if p:
        pi = state.pi[h] if base_logpdf is not None else np.vstack((state.pi[h], aux.pi))
        terms += leaf_binary_score(x[:p], pi, cfg.matlab).sum(axis=1)
    if p < len(x):
        mean = state.mean[h]
        variance = state.variance[h]
        if base_logpdf is None:
            mean = np.vstack((mean, aux.mean))
            variance = np.vstack((variance, aux.variance))
        terms += normal_logpdf(x[p:], mean, variance).sum(axis=1)
    return score


def insert(state, i, table, aux, index):
    j, ell, h = table.theta[index], table.psi[index], index
    k, r, s = state.sizes
    if j >= k:
        new = create(state, 0)
        state.beta[new] = aux.beta[j - k]
        state.sigma2[new] = aux.sigma2[j - k]
        j = new
    else:
        j = state.slots[0, j]
    if ell >= r:
        new = create(state, 1, j)
        state.gamma[new] = aux.gamma[ell - r]
        ell = new
    else:
        ell = state.slots[1, ell]
    if h >= s:
        new = create(state, 2, ell)
        # A conditional leaf is a single posterior draw for the selected path.
        row = 0 if len(aux.pi) == 1 else h - s
        state.pi[new] = aux.pi[row]
        state.mean[new] = aux.mean[row]
        state.variance[new] = aux.variance[row]
        h = new
    else:
        h = state.slots[2, h]
    add(state, i, j, ell, h)


def assignment_loop(state, x, t, y, prior, cfg, rng, order, leaves):
    for i in order:
        old, first_empty = remove(state, i)
        table = paths(state, cfg.n_auxiliary)
        aux = propose(rng, state, prior, cfg, old, first_empty, leaves, i)
        base = None if leaves is None else leaves.log_density[i]
        scores = assignment_log_masses(state, table, aux, x[i], t[i], y[i], cfg, base)
        insert(state, i, table, aux, categorical(scores, rng))


def sweep(state, data, prior, cfg, rng):
    order = rng.permutation(data.n)
    leaves = (
        conditional_leaves(rng, data.x, data.p_binary, cfg)
        if cfg.new_leaf == "conditional"
        else None
    )
    if cfg.backend == "numba":
        from .acceleration import accelerated_sweep

        accelerated_sweep(state, data, prior, cfg, rng, order, leaves)
    else:
        assignment_loop(state, data.x, data.t, data.y, prior, cfg, rng, order, leaves)
