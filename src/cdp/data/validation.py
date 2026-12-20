"""Validation shared by the public API and reference dataset preparation."""

from numbers import Integral

import numpy as np


def require_binary(values, name):
    if not ((values == 0) | (values == 1)).all():
        raise ValueError(f"{name} must contain only 0 and 1")


def numeric(values, name, *, mask=None):
    """Redact masked entries before attempting to convert any values to floats."""
    try:
        if np.ma.isMaskedArray(values):
            native = np.ma.getmaskarray(values)
            mask = native if mask is None else mask | native
            values = np.ma.getdata(values)
        if mask is not None:
            if hasattr(values, "mask") and hasattr(values, "to_numpy"):
                values = values.mask(mask)
            else:
                array = np.asarray(values)
                if np.iscomplexobj(array):
                    raise ValueError
                clean = np.full(array.shape, np.nan)
                clean[~mask] = array[~mask]
                return clean
        if np.iscomplexobj(values):
            raise ValueError
        if hasattr(values, "to_numpy"):
            return values.to_numpy(dtype=float, na_value=np.nan, copy=True)
        return np.array(values, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be real numeric data") from error


def response(values, name, n, binary):
    array = numeric(values, name)
    if array.shape == (n, 1):
        array = array[:, 0]
    if array.shape != (n,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must have {n} finite observations")
    if binary:
        require_binary(array, name)
    if name == "treatment" and array.min() == array.max():
        raise ValueError("Binary treatment must include both treatment levels")
    return np.ascontiguousarray(array)


def binary_indices(columns, binary_covariates):
    """Integer positions or DataFrame column names. The default is all continuous."""
    positions = []
    if isinstance(binary_covariates, (str, bytes)):
        raise ValueError("binary_covariates must be a sequence of names or indices")
    for index in () if binary_covariates is None else binary_covariates:
        if isinstance(index, str) and index in columns:
            index = columns.index(index)
        if (
            not isinstance(index, Integral)
            or isinstance(index, bool)
            or not 0 <= index < len(columns)
            or index in positions
        ):
            raise ValueError(f"Unknown or duplicate binary_covariates entry {index!r}")
        positions.append(int(index))
    return sorted(positions)
