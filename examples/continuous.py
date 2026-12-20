"""Continuous outcomes and named DataFrame columns."""

import pandas as pd

from cdp import CausalDirichletMixture
from cdp.experiments.simulation import simulate

inputs = simulate(80, seed=347, outcome_type="continuous")
frame = pd.DataFrame(inputs.pop("X"), columns=["indicator", "measurement"])
model = CausalDirichletMixture(
    outcome_type="continuous",
    n_iterations=80,
    burn_in=20,
    n_chains=2,
    random_state=14,
    n_predictive=80,
    n_prior_draws=64,
)
model.fit(X=frame, **inputs, binary_covariates=["indicator"])
print(model.estimate_ate())
print(model.result_.acceptance_rates)
print("Diagnostics", model.result_.warnings)
