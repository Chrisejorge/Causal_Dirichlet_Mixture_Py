"""In-memory data passed to the sampler. No simulation truth or filesystem paths."""

import hashlib
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True, slots=True)
class Dataset:
    x: np.ndarray
    t: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    p_binary: int
    order: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    names: tuple[str, ...]

    @property
    def n(self):
        return len(self.t)

    @property
    def p(self):
        return self.x.shape[1]

    @property
    def p_continuous(self):
        return self.p - self.p_binary

    def working_copy(self):
        return replace(self, x=self.x.copy())

    def inverse_transform(self, x):
        """Restore original column order and units, including for posterior imputations."""
        return (self.center + self.scale * x)[..., np.argsort(self.order)]

    def checksum(self) -> str:
        digest = hashlib.sha256(repr((self.names, self.p_binary)).encode())
        for arr in (self.x, self.t, self.y, self.mask, self.order, self.center, self.scale):
            digest.update(repr((arr.dtype.str, arr.shape)).encode())
            digest.update(arr.tobytes())
        return digest.hexdigest()

    def metadata(self) -> dict:
        return dict(
            columns=list(self.names),
            order=self.order.tolist(),
            center=self.center.tolist(),
            scale=self.scale.tolist(),
            n=self.n,
            p=self.p,
            p_binary=self.p_binary,
            n_missing=int(self.mask.sum()),
            checksum=self.checksum(),
        )
