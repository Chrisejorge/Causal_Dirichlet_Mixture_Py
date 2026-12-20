"""Stable node IDs with a compact active list and reusable slots at each depth."""

from typing import NamedTuple

import numpy as np


class ClusterState(NamedTuple):
    z: np.ndarray
    counts: np.ndarray
    slots: np.ndarray
    positions: np.ndarray
    sizes: np.ndarray
    parent: np.ndarray
    beta: np.ndarray
    sigma2: np.ndarray
    gamma: np.ndarray
    pi: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    alpha: np.ndarray

    @classmethod
    def empty(cls, data, cfg):
        n, p = data.x.shape
        slots = np.tile(np.arange(n), (3, 1))
        return cls(
            np.full((n, 3), -1),
            np.zeros((3, n), dtype=int),
            slots,
            slots.copy(),
            np.zeros(3, dtype=int),
            np.full((2, n), -1),
            np.zeros((n, p + 2)),
            np.ones(n),
            np.zeros((n, p + 1)),
            np.full((n, data.p_binary), 0.5),
            np.zeros((n, data.p_continuous)),
            np.ones((n, data.p_continuous)),
            np.array(cfg.initial_alpha, dtype=float),
        )

    def active(self, depth):
        return self.slots[depth, : self.sizes[depth]]

    def create(self, depth, parent=-1):
        return create(self, depth, parent)

    def add(self, i, j, ell, h):
        add(self, i, j, ell, h)

    def remove(self, i):
        return remove(self, i)

    def validate(self):
        """Recompute the partition independently. Always enabled even under python -O."""
        n = len(self.z)
        if self.z.shape != (n, 3) or np.any(self.z < 0) or np.any(self.z >= n):
            raise ValueError("Invalid membership labels")
        if np.any(self.sizes < 1) or np.any(self.sizes > n) or np.any(np.diff(self.sizes) < 0):
            raise ValueError("Invalid occupied node counts")
        if np.any(self.slots < 0) or np.any(self.slots >= n):
            raise ValueError("Slot outside the node table")
        for depth in range(3):
            nodes = self.active(depth)
            if not np.array_equal(self.positions[depth, self.slots[depth]], np.arange(n)):
                raise ValueError("Slot index corrupted")
            count = np.bincount(self.z[:, depth], minlength=n)
            if not np.array_equal(count, self.counts[depth]) or not np.array_equal(
                np.flatnonzero(count), np.sort(nodes)
            ):
                raise ValueError(f"Cluster count mismatch at depth {depth}")
            if depth and not np.array_equal(
                self.parent[depth - 1, self.z[:, depth]], self.z[:, depth - 1]
            ):
                raise ValueError("Wrong cluster parent")
            if depth and np.any(
                self.parent[depth - 1, self.slots[depth, self.sizes[depth] :]] != -1
            ):
                raise ValueError("Empty cluster has an active parent")
        if any(not np.isfinite(x).all() for x in self.arrays().values()):
            raise ValueError("Non-finite cluster state")
        if (
            np.any(self.alpha <= 0)
            or np.any(self.variance <= 0)
            or np.any(self.sigma2 <= 0)
            or np.any(self.pi <= 0)
            or np.any(self.pi >= 1)
        ):
            raise ValueError("Invalid variance, probability or concentration")

    def arrays(self):
        return self._asdict()


def create(state, depth, parent=-1):
    if depth and (parent < 0 or state.positions[depth - 1, parent] >= state.sizes[depth - 1]):
        raise ValueError("Cluster requires an active parent")
    node = state.slots[depth, state.sizes[depth]]
    state.sizes[depth] += 1
    if depth:
        state.parent[depth - 1, node] = parent
    return node


def add(state, i, j, ell, h):
    if state.z[i, 0] != -1 or state.parent[0, ell] != j or state.parent[1, h] != ell:
        raise ValueError("Invalid or duplicate assignment")
    state.z[i] = j, ell, h
    state.counts[0, j] += 1
    state.counts[1, ell] += 1
    state.counts[2, h] += 1


def remove(state, i):
    """Free an emptied suffix while retaining its parameters until the next insertion."""
    old = (state.z[i, 0], state.z[i, 1], state.z[i, 2])
    if old[0] < 0:
        raise ValueError("Observation already removed")
    state.z[i] = -1
    first_empty = 3
    for depth, node in enumerate(old):
        state.counts[depth, node] -= 1
        if state.counts[depth, node] == 0:
            first_empty = min(first_empty, depth)
            release(state, depth, node)
    return old, first_empty


def release(state, depth, node):
    """Move an empty slot to the free list without renumbering active nodes."""
    state.sizes[depth] -= 1
    end = state.sizes[depth]
    pos = state.positions[depth, node]
    last = state.slots[depth, end]
    state.slots[depth, pos] = last
    state.slots[depth, end] = node
    state.positions[depth, last] = pos
    state.positions[depth, node] = end
    if depth:
        state.parent[depth - 1, node] = -1


def reparent(state, child, target, *, depth=0):
    """Move an occupied child to an existing sibling parent or a fresh one (None)."""
    if depth not in (0, 1) or not 0 <= child < len(state.z):
        raise ValueError("Invalid subtree")
    old = state.parent[depth, child]
    if old < 0 or (
        target is not None and (not 0 <= target < len(state.z) or state.counts[depth, target] == 0)
    ):
        raise ValueError("Parent moves require occupied nodes")
    ancestor = state.parent[0, old] if depth == 1 else -1
    if depth == 1 and target is not None and state.parent[0, target] != ancestor:
        raise ValueError("Cannot move a leaf across outcome groups")
    if target == old:
        return old
    size = state.counts[depth + 1, child]
    state.counts[depth, old] -= size
    if state.counts[depth, old] == 0:
        release(state, depth, old)
    if target is None:
        target = create(state, depth, ancestor)
    state.parent[depth, child] = target
    state.z[state.z[:, depth + 1] == child, depth] = target
    state.counts[depth, target] += size
    return target
