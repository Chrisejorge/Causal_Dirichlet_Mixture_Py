"""Within-cluster parameter draws and the complete-data log likelihood."""

import numpy as np

from cdp.clustering.blocks import move_parent, move_treatment
from cdp.clustering.initialization import initial_partition
from cdp.distributions.bernoulli import bernoulli_logpmf, beta_posterior, draw_beta, logistic_logpmf
from cdp.distributions.gaussian import draw_continuous_leaf, normal_logpdf, update_regression
from cdp.distributions.priors import draw_psi, draw_theta

from .metropolis import logistic_step


def initialize(data, prior, cfg, rng):
    state = initial_partition(data, cfg, rng)
    j = state.active(0)
    state.beta[j], state.sigma2[j] = draw_theta(rng, cfg, prior, len(j))
    shared = draw_psi(rng, cfg, prior, len(j))
    ell = state.active(1)
    state.gamma[ell] = shared[state.positions[0, state.parent[0, ell]]]
    update_parameters(state, data, prior, cfg, rng)
    state.validate()
    return state


def update_parameters(state, data, prior, cfg, rng, *, iteration=0):
    """Return accepted and attempted MH moves for theta and psi."""
    design_y = np.column_stack((np.ones(data.n), data.t, data.x))
    design_t = np.column_stack((np.ones(data.n), data.x))
    accepted = np.zeros((2, 2), dtype=int)
    if iteration and cfg.parent_move_interval and iteration % cfg.parent_move_interval == 0:
        # This conditional integrates beta. The Gaussian draws below must come next.
        move_parent(state, design_y, data.y, prior.beta, cfg, rng)
    for j in state.active(0):
        rows = state.z[:, 0] == j
        if cfg.binary:
            state.beta[j], n = logistic_step(
                rng, state.beta[j], design_y[rows], data.y[rows], prior.beta, cfg.beta_variance, cfg
            )
            accepted[0] += (n, cfg.mh_steps)
        else:
            state.beta[j], state.sigma2[j] = update_regression(
                rng, design_y[rows], data.y[rows], prior.beta, state.sigma2[j], cfg
            )
    if iteration and cfg.treatment_move_interval and iteration % cfg.treatment_move_interval == 0:
        move_treatment(state, design_t, data.t, prior.gamma, cfg, rng)
    for ell in state.active(1):
        rows = state.z[:, 1] == ell
        state.gamma[ell], n = logistic_step(
            rng,
            state.gamma[ell],
            design_t[rows],
            data.t[rows],
            prior.gamma,
            cfg.gamma_variance,
            cfg,
        )
        accepted[1] += (n, cfg.mh_steps)
    p = data.p_binary
    for h in state.active(2):
        x = data.x[state.z[:, 2] == h]
        if p:
            state.pi[h] = draw_beta(rng, *beta_posterior(x[:, :p], cfg.a0, cfg.b0))
        if data.p_continuous:
            state.mean[h], state.variance[h] = draw_continuous_leaf(rng, x[:, p:], cfg)
    return accepted


def log_likelihood(state, data, cfg):
    """Condition on the current path of each subject, including current missing X draws."""
    j, ell, h = state.z.T
    beta, gamma = state.beta[j], state.gamma[ell]
    eta_y = beta[:, 0] + data.t * beta[:, 1] + np.einsum("ij,ij->i", data.x, beta[:, 2:])
    eta_t = gamma[:, 0] + np.einsum("ij,ij->i", data.x, gamma[:, 1:])
    total = logistic_logpmf(data.t, eta_t, cfg.matlab).sum()
    if cfg.binary:
        total += logistic_logpmf(data.y, eta_y, cfg.matlab).sum()
    else:
        total += normal_logpdf(data.y, eta_y, state.sigma2[j]).sum()
    p = data.p_binary
    if p:
        total += bernoulli_logpmf(data.x[:, :p], state.pi[h], cfg.matlab).sum()
    if data.p_continuous:
        total += normal_logpdf(data.x[:, p:], state.mean[h], state.variance[h]).sum()
    if not np.isfinite(total):
        raise FloatingPointError("Non-finite complete-data log likelihood")
    return float(total)
