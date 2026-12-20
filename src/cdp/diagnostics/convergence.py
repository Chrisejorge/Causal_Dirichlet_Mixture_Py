"""Rank split diagnostics for scalar, label-invariant quantities."""

import warnings

import numpy as np
from arviz_stats.base import array_stats


def diagnostics(samples):
    """Report missing diagnostics as None, never as evidence for convergence."""
    draws = np.asarray(samples, dtype=float)
    if draws.ndim != 2 or not np.isfinite(draws).all():
        raise ValueError("Expected finite (chains, draws) samples")
    result = dict(ess=None, ess_tail=None, rhat=None, mcse=None)
    if draws.shape[1] < 4 or np.ptp(draws) == 0:
        return result

    def finite(x):
        return float(x) if np.isfinite(x) else None

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        result["ess"] = finite(array_stats.ess(draws, method="bulk"))
        result["ess_tail"] = finite(array_stats.ess(draws, method="tail", prob=(0.05, 0.95)))
        result["mcse"] = finite(array_stats.mcse(draws, method="mean"))
        if draws.shape[0] >= 2:
            result["rhat"] = finite(array_stats.rhat(draws, method="rank"))
    return result


def convergence_warnings(metrics):
    messages = []
    for name, values in metrics.items():
        if values["rhat"] is None:
            messages.append(f"{name} R-hat unavailable")
        elif values["rhat"] > 1.01:
            messages.append(f"{name} R-hat {values['rhat']:.3f} exceeds 1.01")
        for key in ("ess", "ess_tail"):
            if values[key] is None:
                messages.append(f"{name} {key} unavailable")
            elif values[key] < 400:
                messages.append(f"{name} {key} {values[key]:.1f} below 400")
    return messages
