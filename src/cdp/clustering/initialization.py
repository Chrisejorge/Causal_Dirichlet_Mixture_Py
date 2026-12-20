"""Recursively cluster (T,X,Y), (T,X) and X within occupied parents."""

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.cluster.vq import ClusterError, kmeans2

from .state import ClusterState


def partition(x, k, method, rng):
    k = min(k, len(x))
    if k <= 1:
        return np.zeros(len(x), dtype=int)
    distinct = np.unique(x, axis=0)
    k = min(k, len(distinct))
    if k == 1:
        return np.zeros(len(x), dtype=int)
    if method == "ward":
        return cut_tree(linkage(x, method="ward"), n_clusters=k).ravel()
    # Distinct seeds and a retry avoid empty initial clusters with duplicated rows.
    for _ in range(4):
        seeds = distinct[rng.choice(len(distinct), size=k, replace=False)]
        try:
            return kmeans2(x, seeds, iter=30, minit="matrix", missing="raise")[1]
        except ClusterError:
            continue
    return cut_tree(linkage(x, method="ward"), n_clusters=k).ravel()


def initial_partition(data, cfg, rng):
    state = ClusterState.empty(data, cfg)
    designs = (np.column_stack((data.t, data.x, data.y)), np.column_stack((data.t, data.x)), data.x)

    def split(indices, depth, path):
        labels = partition(
            designs[depth][indices], cfg.initial_clusters[depth], cfg.initialization, rng
        )
        for label in np.unique(labels):
            members = indices[labels == label]
            node = state.create(depth, path[-1] if path else -1)
            if depth == 2:
                for i in members:
                    state.add(i, *path, node)
            else:
                split(members, depth + 1, (*path, node))

    split(np.arange(data.n), 0, ())
    state.validate()
    return state
