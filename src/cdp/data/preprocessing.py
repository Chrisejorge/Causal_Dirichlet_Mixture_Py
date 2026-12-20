"""Mask before validation, scaling, initialization and empirical prior estimation."""

import numpy as np

from .dataset import Dataset
from .validation import binary_indices, numeric, require_binary, response


def prepare_data(
    X,
    treatment,
    outcome,
    config,
    binary_covariates=None,
    missing_mask=None,
    *,
    _simulated_reference_mask=None,
) -> Dataset:
    """The private complete-data path is only for reproducing a simulated MATLAB experiment."""
    if hasattr(X, "columns"):
        if not X.columns.is_unique:
            raise ValueError("X must have unique columns")
        for other in (treatment, outcome, missing_mask):
            if (
                hasattr(other, "to_numpy")
                and hasattr(other, "index")
                and not X.index.equals(other.index)
            ):
                raise ValueError("DataFrame and response/mask indices must match")
        if hasattr(missing_mask, "columns") and not X.columns.equals(missing_mask.columns):
            raise ValueError("missing_mask columns must match X")
    supplied = None
    if missing_mask is not None:
        supplied = np.asarray(missing_mask)
        if (
            supplied.shape != np.shape(X)
            or supplied.dtype.kind != "b"
            or np.ma.is_masked(missing_mask)
        ):
            raise ValueError("missing_mask must be a boolean matrix shaped like X")
    x = numeric(X, "X", mask=supplied)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("X must be a two-dimensional matrix with >=2 rows and >=1 column")
    n, p = x.shape
    columns = list(getattr(X, "columns", range(p)))
    binary = binary_indices(columns, binary_covariates)
    order = np.array(binary + [i for i in range(p) if i not in binary])
    t = response(treatment, "treatment", n, True)
    y = response(outcome, "outcome", n, config.binary)
    mask = np.isnan(x)
    if np.isinf(x).any() or mask.all(axis=0).any():
        raise ValueError("X contains infinity or an entirely missing column")
    if (
        config.matlab
        and not config.binary
        and (mask.any() or _simulated_reference_mask is not None)
    ):
        raise ValueError("MATLAB missing-data comparison requires a binary outcome")
    if _simulated_reference_mask is not None and (not config.matlab or mask.any()):
        raise ValueError("Reference initialization requires a complete simulated dataset")
    x = np.ascontiguousarray(x[:, order])
    mask = np.ascontiguousarray(mask[:, order])
    center = np.zeros(p)
    scale = np.ones(p)
    for j in range(p):
        observed = x[~mask[:, j], j]
        if j < len(binary):
            require_binary(observed, f"binary covariate {columns[order[j]]}")
            fill = float(observed.mean() > 0.5)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                fill = observed.mean()
                if config.standardize:
                    center[j] = fill
                    scale[j] = (observed.std(ddof=1) if len(observed) > 1 else 1.0) or 1.0
            if not np.isfinite(fill) or not np.isfinite(scale[j]):
                raise ValueError("Non-finite location or scale. Rescale input columns")
        x[mask[:, j], j] = fill
    x -= center
    x /= scale
    if not np.isfinite(x).all():
        raise ValueError("Non-finite preprocessed values. Rescale input columns")
    if _simulated_reference_mask is not None:
        mask = np.ascontiguousarray(_simulated_reference_mask[:, order])
    return Dataset(x, t, y, mask, len(binary), order, center, scale, tuple(map(str, columns)))
