"""Shared log-domain categorical operations."""

import numpy as np


def probabilities(log_mass):
    log_mass = np.asarray(log_mass, dtype=float)
    peak = np.max(log_mass, axis=-1, keepdims=True)
    if not np.isfinite(peak).all():
        raise FloatingPointError("No finite normalizer for categorical log masses")
    masses = np.exp(log_mass - peak)
    return masses / masses.sum(axis=-1, keepdims=True)


def categorical(log_mass, rng):
    peak = log_mass.max()
    if not np.isfinite(peak):
        raise FloatingPointError("No finite normalizer for categorical log masses")
    mass = np.exp(log_mass - peak)
    cdf = np.cumsum(mass / mass.sum())
    return min(int(np.searchsorted(cdf, rng.random(), side="right")), len(cdf) - 1)
