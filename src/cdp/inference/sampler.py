"""Resumable in-memory Gibbs chain. Persistence is controlled by the caller."""

from dataclasses import dataclass

import numpy as np

from cdp.clustering.assignment import sweep
from cdp.clustering.concentration import update_concentrations
from cdp.clustering.state import ClusterState
from cdp.config import ModelConfig
from cdp.data.dataset import Dataset
from cdp.distributions.priors import Priors
from cdp.effects.estimators import effect_names, estimate
from cdp.effects.integration import PriorDraws

from .gibbs import initialize, log_likelihood, update_parameters
from .imputation import impute

TRACE_NAMES = (
    "log_likelihood",
    "n_theta",
    "n_psi",
    "n_omega",
    "alpha_theta",
    "alpha_psi",
    "alpha_omega",
)
ACCEPT_NAMES = ("outcome", "treatment", "imputation")


def generator(seed, chain, stream):
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(chain, stream)))
    )


@dataclass(slots=True)
class Chain:
    config: ModelConfig
    chain_id: int
    data: Dataset
    dataset_checksum: str
    prior: Priors
    state: ClusterState
    rng: np.random.Generator
    predictive_rng: np.random.Generator
    prior_draws: PriorDraws
    trace: np.ndarray
    acceptance: np.ndarray
    effects: np.ndarray
    imputed_sum: np.ndarray
    iteration: int = 0
    position: int = 0

    @classmethod
    def create(cls, data, cfg, prior, chain_id):
        data = data.working_copy()
        rng, predictive_rng, base_rng = (generator(cfg.random_state, chain_id, s) for s in range(3))
        state = initialize(data, prior, cfg, rng)
        return cls(
            cfg,
            chain_id,
            data,
            data.checksum(),
            prior,
            state,
            rng,
            predictive_rng,
            PriorDraws.generate(base_rng, prior, cfg),
            np.zeros((cfg.n_iterations, len(TRACE_NAMES))),
            np.zeros((cfg.n_iterations, len(ACCEPT_NAMES), 2), dtype=np.int64),
            np.zeros((len(cfg.effect_iterations), len(effect_names(cfg.binary)))),
            np.zeros(int(data.mask.sum())),
        )

    def step(self):
        """One full sweep. A checkpoint can be taken only after this method returns."""
        i = self.iteration
        cfg, s, d, rng = self.config, self.state, self.data, self.rng
        if i >= cfg.n_iterations:
            raise ValueError("Chain has finished")
        sweep(s, d, self.prior, cfg, rng)
        self.acceptance[i, :2] = update_parameters(s, d, self.prior, cfg, rng, iteration=i + 1)
        update_concentrations(s, cfg, rng)
        if self.imputed_sum.size:
            self.acceptance[i, 2] = impute(s, d, cfg, rng)
            if i >= cfg.burn_in:
                self.imputed_sum += d.x[d.mask]
        self.trace[i, 0] = log_likelihood(s, d, cfg)
        self.trace[i, 1:4] = s.sizes
        self.trace[i, 4:] = s.alpha
        if i + 1 in cfg.effect_iterations:
            self.effects[self.position] = estimate(
                s, self.prior, self.prior_draws, cfg, self.predictive_rng
            )
            self.position += 1
        if (cfg.check_every and (i + 1) % cfg.check_every == 0) or i + 1 == cfg.n_iterations:
            s.validate()
        self.iteration = i + 1

    def run(self, *, until=None, callback=None):
        stop = self.config.n_iterations if until is None else until
        if not self.iteration <= stop <= self.config.n_iterations:
            raise ValueError("Invalid stopping iteration")
        while self.iteration < stop:
            self.step()
            if callback is not None:
                callback(self)
        return self
