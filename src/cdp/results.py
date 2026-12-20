"""Compact posterior arrays, diagnostics and portable, pickle-free persistence."""

import json
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from cdp import __version__
from cdp.config import ModelConfig
from cdp.diagnostics.convergence import convergence_warnings, diagnostics
from cdp.effects.estimators import effect_names, summarize
from cdp.experiments.storage import read_npz, write_npz
from cdp.inference.sampler import ACCEPT_NAMES, TRACE_NAMES


def peak_memory_mib():
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(rss) / (1024**2 if sys.platform == "darwin" else 1024)
    except ImportError:
        return None


@dataclass
class ChainOutput:
    effects: np.ndarray
    trace: np.ndarray
    acceptance: np.ndarray
    imputation_mean: np.ndarray
    imputation_last: np.ndarray

    @classmethod
    def from_chain(cls, chain):
        data = chain.data
        col = np.where(data.mask)[1]
        mean = chain.imputed_sum / (chain.config.n_iterations - chain.config.burn_in)
        return cls(
            chain.effects,
            chain.trace,
            chain.acceptance,
            data.center[col] + data.scale[col] * mean,
            data.center[col] + data.scale[col] * data.x[data.mask],
        )


@dataclass
class FitResult:
    config: ModelConfig
    info: dict
    effects: np.ndarray
    trace: np.ndarray
    acceptance: np.ndarray
    imputation_mean: np.ndarray
    imputation_last: np.ndarray
    missing_indices: np.ndarray

    def __post_init__(self):
        cfg = self.config
        c, n = cfg.n_chains, cfg.n_iterations
        p = self.info["preprocessing"]["n_missing"]
        for key, shape in {
            "effects": (c, len(cfg.effect_iterations), len(effect_names(cfg.binary))),
            "trace": (c, n, len(TRACE_NAMES)),
            "acceptance": (c, n, len(ACCEPT_NAMES), 2),
            "imputation_mean": (c, p),
            "imputation_last": (c, p),
            "missing_indices": (p, 2),
        }.items():
            array = getattr(self, key)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Invalid saved array {key}, expected shape {shape}")
            array.flags.writeable = False

    @property
    def samples(self):
        return {
            name: self.effects[:, :, i] for i, name in enumerate(effect_names(self.config.binary))
        }

    @property
    def traces(self):
        return {name: self.trace[:, :, i] for i, name in enumerate(TRACE_NAMES)}

    @property
    def acceptance_rates(self):
        totals = self.acceptance.sum(axis=1)
        return {
            name: [float(a / b) if b else None for a, b in totals[:, i]]
            for i, name in enumerate(ACCEPT_NAMES)
        }

    @cached_property
    def metrics(self):
        out = {}
        series = {
            **self.samples,
            **{name: v[:, self.config.burn_in :] for name, v in self.traces.items()},
        }
        for name, draws in series.items():
            out[name] = {
                **summarize(draws, self.config.credible_level, matlab=self.config.matlab),
                **diagnostics(draws),
            }
        return out

    @cached_property
    def warnings(self):
        messages = convergence_warnings(self.metrics)
        if self.config.matlab:
            messages.insert(0, "MATLAB policy is a source comparison. See scientific_audit.md")
        for label in self.info["regularized"]:
            messages.append(f"{label} empirical prior used the ridge fallback")
        for name, rates in self.acceptance_rates.items():
            if any(x is not None and (x < 0.05 or x > 0.95) for x in rates):
                messages.append(f"{name} MH acceptance outside [0.05,0.95]")
        return messages

    def save(self, path):
        path = Path(path)
        metadata = dict(
            schema=1, package_version=__version__, config=self.config.to_dict(), info=self.info
        )
        arrays = {k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)}
        write_npz(
            path / "posterior.npz",
            metadata=np.array(json.dumps(metadata, allow_nan=False)),
            **arrays,
        )

    @classmethod
    def load(cls, path):
        path = Path(path)
        if (path / "posterior").is_dir():
            path = path / "posterior"
        arrays = read_npz(path / "posterior.npz")
        meta = json.loads(str(arrays.pop("metadata")))
        if meta["schema"] != 1:
            raise ValueError("Unsupported CDP result schema")
        return cls(ModelConfig(**meta["config"]), meta["info"], **arrays)
