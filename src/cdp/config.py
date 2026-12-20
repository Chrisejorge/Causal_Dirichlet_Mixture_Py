"""Serializable model settings. Experiment storage is configured separately."""

from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from typing import Literal


def check_integer(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    outcome_type: Literal["binary", "continuous"] = "binary"
    n_iterations: int = 1000
    burn_in: int = 200
    n_chains: int = 1
    random_state: int = 42
    effect_interval: int = 1
    effect_start: int | None = None
    n_auxiliary: int = 5
    new_leaf: Literal["prior", "conditional"] = "prior"
    parent_move_interval: int = 0
    treatment_move_interval: int = 0
    n_prior_draws: int = 512
    n_predictive: int = 256
    initialization: Literal["kmeans", "ward"] = "kmeans"
    initial_clusters: tuple[int, int, int] = (2, 2, 2)
    initial_alpha: tuple[float, float, float] = (1.0, 1.0, 1.0)
    alpha_shape: float = 1.0
    alpha_rate: float = 1.0
    beta_variance: float = 4.0
    gamma_variance: float = 4.0
    sigma_shape: float = 1.0
    sigma_scale: float = 1.0
    a0: float = 1.0
    b0: float = 1.0
    nu0: float = 2.0
    tau0: float = 1.0
    c0: float = 0.5
    mu0: float = 0.0
    mh_proposal: Literal["isotropic", "preconditioned"] = "isotropic"
    mh_scale: float = 0.1
    mh_steps: int = 1
    imputation_scale: float = 0.1
    credible_level: float = 0.95
    standardize: bool = True
    check_every: int = 0
    continuous_prior: Literal["independent", "scaled"] = "independent"
    backend: Literal["numpy", "numba"] = "numpy"
    policy: Literal["validated", "matlab"] = "validated"

    def __post_init__(self):
        for key, choices in (
            ("outcome_type", ("binary", "continuous")),
            ("initialization", ("kmeans", "ward")),
            ("continuous_prior", ("independent", "scaled")),
            ("mh_proposal", ("isotropic", "preconditioned")),
            ("new_leaf", ("prior", "conditional")),
            ("backend", ("numpy", "numba")),
            ("policy", ("validated", "matlab")),
        ):
            if getattr(self, key) not in choices:
                raise ValueError(f"{key} must be one of {choices}")
        if self.matlab and self.new_leaf != "prior":
            raise ValueError("MATLAB comparison requires prior leaf auxiliaries")
        if self.matlab and self.mh_proposal != "isotropic":
            raise ValueError("MATLAB comparison requires the isotropic MH proposal")
        if self.matlab and self.continuous_prior != "independent":
            raise ValueError("The MATLAB comparison has its own Gaussian update")
        for key in (
            "n_iterations",
            "n_chains",
            "effect_interval",
            "n_auxiliary",
            "n_prior_draws",
            "n_predictive",
            "mh_steps",
        ):
            check_integer(key, getattr(self, key))
        for key in ("random_state", "burn_in", "check_every", "parent_move_interval"):
            check_integer(key, getattr(self, key), 0)
        if self.parent_move_interval and (self.binary or self.matlab):
            raise ValueError("Parent moves require validated continuous outcomes")
        check_integer("treatment_move_interval", self.treatment_move_interval, 0)
        if self.treatment_move_interval and self.matlab:
            raise ValueError("Treatment parent moves require the validated policy")
        if self.burn_in >= self.n_iterations:
            raise ValueError("burn_in must be less than n_iterations")
        if self.effect_start is not None:
            check_integer("effect_start", self.effect_start, max(1, self.burn_in))
        if not self.effect_iterations:
            raise ValueError("No retained effects. Reduce effect_interval or increase n_iterations")
        if not isinstance(self.standardize, bool):
            raise ValueError("standardize must be boolean")
        for key in ("initial_clusters", "initial_alpha"):
            values = getattr(self, key)
            if not isinstance(values, (tuple, list)) or len(values) != 3:
                raise ValueError(f"{key} must have three entries")
            object.__setattr__(self, key, tuple(values))
        for count in self.initial_clusters:
            check_integer("initial_clusters", count)
        for key in (
            "alpha_shape",
            "alpha_rate",
            "beta_variance",
            "gamma_variance",
            "sigma_shape",
            "sigma_scale",
            "a0",
            "b0",
            "nu0",
            "tau0",
            "c0",
            "mu0",
            "mh_scale",
            "imputation_scale",
            "credible_level",
            "initial_alpha",
        ):
            for value in self.initial_alpha if key == "initial_alpha" else [getattr(self, key)]:
                if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                    raise ValueError(f"{key} must contain finite numbers")
                if key != "mu0" and value <= 0:
                    raise ValueError(f"{key} must be positive")
        if self.credible_level >= 1:
            raise ValueError("credible_level must be in (0,1)")

    @property
    def binary(self) -> bool:
        return self.outcome_type == "binary"

    @property
    def scaled(self) -> bool:
        return self.continuous_prior == "scaled"

    @property
    def matlab(self) -> bool:
        return self.policy == "matlab"

    @property
    def effect_iterations(self) -> range:
        """One-based iterations. Explicit start also supports the inclusive MATLAB boundary."""
        every = self.effect_interval
        first = self.effect_start or (self.burn_in // every + 1) * every
        return range(first, self.n_iterations + 1, every)

    def to_dict(self) -> dict:
        return asdict(self)
