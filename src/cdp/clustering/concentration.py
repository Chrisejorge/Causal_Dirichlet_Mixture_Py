"""Escobar–West at the root and shared, grouped concentration updates below it."""

import numpy as np


def root_parameters(eta, n, k, shape, rate, matlab=False):
    adjusted_rate = rate - np.log(eta)
    low = shape + k - 1
    mixture = low / (low + n * ((1 - np.log(eta)) if matlab else adjusted_rate))
    return low, adjusted_rate, mixture


def root_draw(rng, current, n, k, shape, rate, matlab=False):
    eta = rng.beta(current + 1, n)
    low, rate, mix = root_parameters(eta, n, k, shape, rate, matlab)
    return rng.gamma(low + (rng.random() < mix), 1 / rate)


def grouped_draw(rng, current, sizes, n_children, shape, rate):
    e = rng.beta(1 + current, sizes)
    z = rng.random(len(sizes)) < sizes / (sizes + current)
    return rng.gamma(shape + n_children - z.sum(), 1 / (rate - np.log(e).sum()))


def update_concentrations(state, cfg, rng):
    state.alpha[0] = root_draw(
        rng,
        state.alpha[0],
        len(state.z),
        state.sizes[0],
        cfg.alpha_shape,
        cfg.alpha_rate,
        cfg.matlab,
    )
    for d in (1, 2):
        sizes = state.counts[d - 1, state.active(d - 1)]
        state.alpha[d] = grouped_draw(
            rng, state.alpha[d], sizes, state.sizes[d], cfg.alpha_shape, cfg.alpha_rate
        )
