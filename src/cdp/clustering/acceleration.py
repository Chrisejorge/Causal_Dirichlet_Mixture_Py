"""Optional Numba compilation of the same assignment loop and supporting functions."""

import os
from typing import NamedTuple

try:
    from numba import njit
    from numba.extending import register_jitable
except ImportError as error:
    raise ImportError(
        "backend='numba' requires the fast extra. Install causal-dirichlet-mixture[fast]"
    ) from error

from cdp.distributions.bernoulli import draw_beta
from cdp.distributions.priors import Priors

from . import assignment as core
from .state import release


class KernelSettings(NamedTuple):
    n_auxiliary: int
    binary: bool
    matlab: bool
    scaled: bool
    beta_variance: float
    gamma_variance: float
    sigma_shape: float
    sigma_scale: float
    a0: float
    b0: float
    nu0: float
    tau0: float
    c0: float
    mu0: float


for function in (
    core.active_nodes,
    core.paths,
    core.path_table,
    core.propose,
    core.retain,
    core.add,
    core.create,
    release,
    core.remove,
    core.insert,
    core.categorical,
    draw_beta,
    core.draw_theta,
    core.draw_psi,
    core.draw_omega,
    core.binary_score,
    core.leaf_binary_score,
    core.normal_logpdf,
    core.assignment_log_masses,
):
    register_jitable(function)

_compiled = njit(core.assignment_loop, cache=bool(os.getenv("NUMBA_CACHE_DIR")))


def accelerated_sweep(state, data, prior, cfg, rng, order, leaves):
    settings = KernelSettings(
        cfg.n_auxiliary,
        cfg.binary,
        cfg.matlab,
        cfg.scaled,
        *(float(getattr(cfg, key)) for key in KernelSettings._fields[4:]),
    )
    _compiled(
        state, data.x, data.t, data.y, Priors(prior.beta, prior.gamma), settings, rng, order, leaves
    )
