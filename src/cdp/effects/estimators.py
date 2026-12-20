"""Potential outcome summaries and equal-tailed posterior intervals."""

import numpy as np
from scipy.special import logsumexp

from .integration import conditional_means, sample_predictive


def contrasts(predictions, binary):
    """Binary inputs are log risks to keep even very small marginal ratios stable."""
    predictions = np.asarray(predictions, dtype=float)
    if predictions.ndim != 2 or predictions.shape[1] != 2 or len(predictions) == 0:
        raise ValueError("Expected a non-empty two-column prediction matrix")
    if binary:
        logs = logsumexp(predictions, axis=0) - np.log(len(predictions))
        control, treated = np.exp(logs)
        result = np.array([control, treated, treated - control, np.exp(logs[1] - logs[0])])
    else:
        control, treated = predictions.mean(axis=0)
        result = np.array([control, treated, treated - control])
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite marginal causal effect")
    return result


def estimate(state, prior, draws, cfg, rng):
    x, mix, _ = sample_predictive(state, prior, cfg, rng)
    return contrasts(conditional_means(x, mix, draws, cfg), cfg.binary)


def effect_names(binary):
    return ("control", "treated", "ate") + (("relative_risk",) if binary else ())


def summarize(samples, level=0.95, truth=None, *, matlab=False):
    values = np.asarray(samples).ravel()
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Expected at least one finite draw and no invalid draws")
    q = (1 - level) / 2
    lower, median, upper = np.quantile(
        values, [q, 0.5, 1 - q], method="hazen" if matlab else "linear"
    )
    result = dict(
        mean=float(values.mean()),
        median=float(median),
        sd=float(values.std(ddof=1)) if len(values) > 1 else None,
        lower=float(lower),
        upper=float(upper),
        width=float(upper - lower),
        level=level,
    )
    if truth is not None:
        result["covered"] = bool(lower < truth < upper if matlab else lower <= truth <= upper)
    return result
