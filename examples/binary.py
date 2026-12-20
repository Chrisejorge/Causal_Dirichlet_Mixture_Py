"""Short in-memory binary fit. Use more draws for scientific work."""

from cdp import CausalDirichletMixture
from cdp.experiments.simulation import simulate

inputs = simulate(100, seed=247, outcome_type="binary")
model = CausalDirichletMixture(
    n_iterations=100,
    burn_in=40,
    effect_interval=3,
    n_chains=2,
    random_state=42,
    n_predictive=100,
    n_prior_draws=128,
)
model.fit(**inputs, binary_covariates=[0])
print(model.summary().to_string())
print("Risk difference", model.estimate_risk_difference())
print("Relative risk", model.estimate_relative_risk())
print("Diagnostics", model.result_.warnings)
