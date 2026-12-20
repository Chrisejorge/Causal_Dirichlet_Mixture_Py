"""Use NaNs for actual missing values. Simulate the mask separately in this demo."""

import numpy as np

from cdp import CausalDirichletMixture
from cdp.experiments.simulation import observed_mar, simulate

inputs = simulate(80, seed=539, outcome_type="binary")
mask = observed_mar(inputs, np.random.default_rng(31))
inputs["X"][mask] = np.nan
model = CausalDirichletMixture(
    n_iterations=80, burn_in=20, n_chains=2, n_predictive=80, n_prior_draws=64, imputation_scale=0.7
)
model.fit(**inputs, binary_covariates=[0])
print(model.estimate_relative_risk())
result = model.result_
print("First missing row and column indices", result.missing_indices[:5])
print("Imputed posterior means in input units", result.imputation_mean.mean(axis=0)[:5])
print("Diagnostics", result.warnings)
