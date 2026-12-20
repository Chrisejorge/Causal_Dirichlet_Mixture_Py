"""Independent, known-effect mechanisms for registered validation only."""

import numpy as np
from scipy.special import expit

from .storage import preserve_json, read_npz, sha256, write_npz


def simulate(n, seed, outcome_type):
    """Generate observations. Ground truth is never returned in fitting inputs."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 2, n)
    z = rng.standard_normal(n)
    t = rng.binomial(1, expit(-0.4 + 0.8 * b + 0.3 * z))
    if outcome_type == "binary":
        y = rng.binomial(1, expit(np.log(3.0) * (t + b - 1)))
    elif outcome_type == "continuous":
        y = 1 + 1.25 * t + b - 0.5 * z + rng.standard_normal(n)
    else:
        raise ValueError("Unknown simulation type")
    return dict(X=np.column_stack((b, z)), treatment=t, outcome=y)


def observed_mar(inputs, rng):
    """Independent masks given observed treatment and response only."""
    prob = expit(-2 + 0.8 * inputs["treatment"] + 0.6 * inputs["outcome"])
    return rng.random(inputs["X"].shape) < prob[:, None]


def simulate_sim7(n, seed):
    """Chapter 4, Sim-7. Separate from the 84-covariate Scenario 3 files."""
    rng = np.random.default_rng(seed)
    covariance = np.full((4, 4), 0.3)
    np.fill_diagonal(covariance, 1.0)
    x = rng.standard_normal((n, 4)) @ np.linalg.cholesky(covariance).T
    x1, x2, x3, x4 = x.T
    t = rng.binomial(1, expit(0.3 * x.sum(axis=1)))
    first = rng.random(n) < expit(6.0 - 12.0 * x1)
    mean1 = -4 + 2 * t - 0.5 * x2 - x3 + 0.5 * x4
    mean2 = 4 + 0.4 * t + 0.5 * x2**2 - 0.8 * np.maximum(x3, 0.0)
    y = rng.normal(np.where(first, mean1, mean2), np.where(first, 1.0, 4.0))
    return dict(X=x, treatment=t, outcome=y)


def synthetic_record(home, n, replicate, seed, outcome_type, *, generator="v1"):
    if generator == "thesis_sim7" and outcome_type == "continuous":
        data = simulate_sim7(n, seed)
        truth = {"ate": 1.503}
        binary = []
    elif generator == "v1":
        data = simulate(n, seed, outcome_type)
        truth = {"ate": 0.25, "relative_risk": 5 / 3} if outcome_type == "binary" else {"ate": 1.25}
        binary = [0]
    else:
        raise ValueError("Unsupported synthetic generator or outcome")
    key = f"{generator}_{outcome_type}_n{n}_r{replicate}_s{seed}"
    root = home / "datasets" / "synthetic"
    path = root / f"{key}.npz"
    if path.exists():
        old = read_npz(path)
        if data.keys() != old.keys() or any(
            not np.array_equal(values, old[k]) for k, values in data.items()
        ):
            raise ValueError(f"Existing synthetic input does not match the generator for {key}")
    else:
        write_npz(path, **data)
    record = dict(
        dataset_id=key,
        input=f"synthetic/{key}.npz",
        input_sha256=sha256(path),
        valid=True,
        scenario="synthetic",
        generator=generator,
        data_seed=seed,
        n=n,
        replicate=replicate,
        binary_covariates=binary,
        continuous_covariates=list(range(len(binary), data["X"].shape[1])),
        outcome_type=outcome_type,
    )
    preserve_json(root / f"{key}.json", record)
    preserve_json(root / "truth" / f"{key}.json", truth)
    return record
