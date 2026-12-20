"""YAML schema and deterministic assignment of batches, datasets and model streams."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from cdp.config import ModelConfig, check_integer

from .datasets import SCENARIOS

BENCHMARKS = (
    "scenario1",
    "scenario1_mar",
    "scenario3",
    "synthetic_binary",
    "synthetic_mar",
    "synthetic_continuous",
)
WORKFLOWS = BENCHMARKS + ("thesis_sim7",)


@dataclass(frozen=True)
class Experiment:
    scenario: str
    sizes: list[int]
    replicates: list[int]
    model: dict
    seed: int = 20261220
    jobs: int = 1
    storage: str = "standard"
    checkpoint_interval: int = 100
    figures: bool = True

    def __post_init__(self):
        if self.scenario not in WORKFLOWS:
            raise ValueError(f"scenario must be one of {WORKFLOWS}")
        if self.storage not in ("minimal", "standard", "full"):
            raise ValueError("Unknown storage mode")
        if type(self.figures) is not bool:
            raise ValueError("figures must be boolean")
        for key in ("jobs", "checkpoint_interval"):
            check_integer(key, getattr(self, key))
        check_integer("seed", self.seed, 0)
        for key in ("sizes", "replicates"):
            values = getattr(self, key)
            if not isinstance(values, list) or not values or len(values) != len(set(values)):
                raise ValueError(f"{key} must be a nonempty list without duplicates")
            for value in values:
                check_integer(key, value, 2 if key == "sizes" else 1)
        if self.reference:
            if set(self.sizes) - set(SCENARIOS[self.reference][0]) or max(self.replicates) > 10:
                raise ValueError("Dataset not available at the pinned commit")
        if not isinstance(self.model, dict) or "random_state" in self.model:
            raise ValueError("Use an experiment seed and a model mapping without random_state")
        if (
            self.settings(self.sizes[0], self.replicates[0])["model"]["outcome_type"]
            != self.outcome_type
        ):
            raise ValueError("Outcome type does not match scenario")

    @property
    def reference(self):
        if self.scenario.startswith("scenario"):
            return "scen3" if self.scenario == "scenario3" else "scen1"
        return None

    @property
    def outcome_type(self):
        return (
            "continuous"
            if self.scenario in ("scenario3", "synthetic_continuous", "thesis_sim7")
            else "binary"
        )

    @property
    def mask(self):
        return self.scenario.endswith("_mar")

    def settings(self, n, replicate):
        # Independent of job order, the number of workers and other requested sizes.
        # The synthetic binary and MAR workflows deliberately share complete inputs.
        def seed(stream, workflow):
            return int(
                np.random.SeedSequence([self.seed, n, replicate, workflow, stream]).generate_state(
                    1, dtype=np.uint64
                )[0]
            )

        index = WORKFLOWS.index(self.scenario)
        model = ModelConfig(
            **{"outcome_type": self.outcome_type, **self.model}, random_state=seed(0, index)
        )
        return dict(
            scenario=self.scenario,
            n=n,
            replicate=replicate,
            seed=self.seed,
            mask_seed=seed(1, index) if self.mask else None,
            data_seed=seed(
                2, 2 if self.scenario == "thesis_sim7" else int(self.outcome_type == "binary")
            )
            if not self.reference
            else None,
            storage=self.storage,
            figures=self.figures and self.storage != "minimal",
            checkpoint_interval=self.checkpoint_interval,
            model=model.to_dict(),
        )

    def disk_estimate(self):
        """Conservative uncompressed planning estimate, excluding shared datasets."""
        total = 0
        p = (
            sum(SCENARIOS[self.reference][1:])
            if self.reference
            else (4 if self.scenario == "thesis_sim7" else 2)
        )
        for n in self.sizes:
            cfg = ModelConfig(**self.settings(n, self.replicates[0])["model"])
            draws = len(cfg.effect_iterations)
            chain = (13 * cfg.n_iterations + 4 * draws + 2 * p * n) * 8
            state = n * (5 * p + 30) * 8
            snapshots = draws * (state + 4096) if self.storage == "full" else 0
            per_fit = cfg.n_chains * (4 * chain + 3 * state + snapshots) + 2**17
            if self.figures and self.storage != "minimal":
                per_fit += 2**21
            total += per_fit * len(self.replicates)
        return total

    def as_dict(self):
        return asdict(self)


def load_config(path):
    path = Path(path)
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("Expected a YAML mapping")
    if "model_file" in payload:
        defaults = yaml.safe_load((path.parent / payload.pop("model_file")).read_text())
        payload["model"] = {**defaults, **payload.get("model", {})}
    return Experiment(**payload)
