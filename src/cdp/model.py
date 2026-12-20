"""Public Python interface and shared driver for API and experiment fits."""

from dataclasses import fields
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .config import ModelConfig
from .data.preprocessing import prepare_data
from .distributions.priors import Priors
from .experiments.storage import unique_id
from .inference.sampler import Chain
from .results import ChainOutput, FitResult, peak_memory_mib


def fit_dataset(data, cfg, *, checkpoint=None, run_id=None):
    """Fit a prepared dataset. A persistence adapter may restore and observe each chain."""
    start = perf_counter()
    outputs = []
    with threadpool_limits(limits=1, user_api="blas"):
        prior = Priors.estimate(data, cfg)
        for chain_id in range(cfg.n_chains):
            chain = Chain.create(data, cfg, prior, chain_id)
            if checkpoint is not None:
                checkpoint.restore(chain)
            chain.run(callback=checkpoint)
            outputs.append(ChainOutput.from_chain(chain))
    arrays = {f.name: np.stack([getattr(o, f.name) for o in outputs]) for f in fields(ChainOutput)}
    row, col = np.where(data.mask)
    info = dict(
        run_id=run_id or unique_id(),
        runtime_seconds=perf_counter() - start,
        peak_memory_mib=peak_memory_mib(),
        preprocessing=data.metadata(),
        regularized=list(prior.regularized),
        prior_beta=prior.beta.tolist(),
        prior_gamma=prior.gamma.tolist(),
    )
    return FitResult(cfg, info, missing_indices=np.column_stack((row, data.order[col])), **arrays)


class CausalDirichletMixture:
    """Three-level mixture for binary treatments and binary or continuous outcomes.

    Pass any ModelConfig settings by name. The default is one CPU chain.
    No experiment directories are used by fit().
    """

    def __init__(self, outcome_type="binary", **settings):
        self.config = ModelConfig(outcome_type=outcome_type, **settings)
        self._result = None

    @property
    def result_(self):
        if self._result is None:
            raise RuntimeError("Call fit() or load() before accessing results")
        return self._result

    def fit(self, X, treatment, outcome, binary_covariates=None, *, missing_mask=None):
        """Fit observed data. Indicate binary X by index or DataFrame column name.

        Missing values can be NaNs or True entries of a separate boolean mask.
        Continuous columns are standardized using observed entries by default.
        """
        data = prepare_data(X, treatment, outcome, self.config, binary_covariates, missing_mask)
        self._result = fit_dataset(data, self.config)
        return self

    @property
    def posterior_samples(self):
        """Dictionary of read-only samples with shape (chain, retained draw)."""
        samples = self.result_.samples
        if self.config.binary:
            samples["risk_difference"] = samples["ate"]
        return samples

    def summary(self):
        """DataFrame of pooled posterior summaries and chain diagnostics."""
        import pandas as pd

        return pd.DataFrame.from_dict(self.result_.metrics, orient="index")

    def estimate_ate(self):
        return dict(self.result_.metrics["ate"])

    def estimate_risk_difference(self):
        if not self.config.binary:
            raise ValueError("Risk difference requires a binary outcome")
        return self.estimate_ate()

    def estimate_relative_risk(self):
        if not self.config.binary:
            raise ValueError("Relative risk requires a binary outcome")
        return dict(self.result_.metrics["relative_risk"])

    def plot_diagnostics(self):
        """Return a Matplotlib figure without showing or saving it."""
        from .diagnostics.plots import plot_diagnostics

        return plot_diagnostics(self.result_)

    def save(self, path):
        """Save the compact posterior and preprocessing metadata to a directory."""
        self.result_.save(path)

    @classmethod
    def load(cls, path):
        """Load from a saved model directory or a CLI run directory."""
        result = FitResult.load(path)
        model = cls(**result.config.to_dict())
        model._result = result
        return model
