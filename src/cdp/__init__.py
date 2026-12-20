"""Inference with three-level causal Dirichlet process mixtures."""

__version__ = "0.1.0"

from .config import ModelConfig
from .model import CausalDirichletMixture

__all__ = ["CausalDirichletMixture", "ModelConfig", "__version__"]
