"""Independent small transition checks for the assignment_fixtures.m output."""

import numpy as np

from cdp.clustering.assignment import sweep
from cdp.clustering.state import ClusterState
from cdp.config import ModelConfig
from cdp.data.preprocessing import prepare_data
from cdp.distributions.priors import Priors
from cdp.inference.metropolis import logistic_step


def two_subjects(kind, policy, depth):
    # Depth 0 is the neutral-likelihood check. 1, 2, 3 force a new root, child or leaf.
    alpha = [1 / 3, 1 / 2, 1]
    if depth:
        alpha = [1e-20] * 3
        alpha[depth - 1] = 1e20
    cfg = ModelConfig(
        outcome_type=kind,
        policy=policy,
        initial_alpha=alpha,
        n_auxiliary=1 if depth else 3,
        beta_variance=1e-12,
        gamma_variance=1e-12,
        sigma_shape=1e10,
        sigma_scale=1e10,
        nu0=1e10,
        c0=1e10,
        a0=1e10,
        b0=1e10,
        standardize=False,
    )
    data = prepare_data([[0, -1], [1, 1]], [0, 1], [1, 0 if cfg.binary else -1], cfg, [0])
    prior = Priors(np.zeros(4), np.zeros(3))
    state = ClusterState.empty(data, cfg)
    state.create(0)
    state.create(1, 0)
    state.create(2, 0)
    state.add(0, 0, 0, 0)
    second = [0] * 3
    if depth:
        for level in range(depth - 1, 3):
            second[level] = state.create(level, second[level - 1] if level else -1)
        state.beta[:, 0] = [0.25, 0.5]
        state.gamma[:, 0] = [-0.25, -0.5]
        state.pi[:, 0] = [0.25, 0.5]
    state.add(1, *second)
    state.validate()
    return data, cfg, prior, state


def python_sweeps(kind, policy):
    rng = np.random.default_rng(7321 if kind == "binary" else 7322)
    stats = []
    for depth in range(4):
        data, cfg, prior, initial = two_subjects(kind, policy, depth)
        counts = np.zeros(4, int)

        def markers(s):
            return [
                np.sort(a[s.active(level), 0]) for level, a in enumerate((s.beta, s.gamma, s.pi))
            ]

        for _ in range(1 if depth else 4000):
            state = ClusterState(*(x.copy() for x in initial))
            sweep(state, data, prior, cfg, rng)
            state.validate()
            counts[int(state.sizes.sum()) - 3] += 1
        if depth:
            retained = [
                bool(np.array_equal(a, b))
                for a, b in zip(markers(initial), markers(state), strict=True)
            ]
            stats.append(dict(counts=counts.tolist(), kept=retained))
        else:
            stats.append(counts.tolist())
    return stats


class Replay:
    """Translate the recorded proposal and uniform to the actual Python step's inputs."""

    def __init__(self, delta, u):
        self.delta = delta
        self.u = u

    def normal(self, loc, scale, shape):
        if (loc, scale, shape) != (0.0, 0.1, self.delta.shape):
            raise ValueError("Unexpected MH proposal")
        return self.delta

    def exponential(self):
        return -np.log(self.u)


def replay(raw):
    x, y, current, center, moves = (
        np.asarray(raw[k], dtype=float) for k in ("design", "y", "current", "center", "moves")
    )
    d = len(current)
    if moves.shape != (256, 2 * d + 1) or not np.isfinite(moves).all():
        raise ValueError("Invalid replay data")

    def kernel(coef):
        risk = 1 / (1 + np.exp(-x @ coef))
        return np.where(y == 1, risk, 1 - risk).prod() * np.exp(-np.square(coef - center).sum() / 8)

    configs = [ModelConfig(policy=mode) for mode in ("validated", "matlab")]
    n_accepted = errors = 0
    for row in moves:
        proposal, u, observed = row[:d], row[d], row[d + 1 :]
        accept = u < kernel(proposal) / kernel(current)
        target = proposal if accept else current
        n_accepted += int(accept)
        errors += int(not np.allclose(observed, target, atol=1e-12, rtol=0))
        for cfg in configs:
            value, n = logistic_step(Replay(proposal - current, u), current, x, y, center, 4.0, cfg)
            errors += int(n != accept or not np.allclose(value, target, atol=1e-12, rtol=0))
    return dict(accepted=n_accepted, disagreements=errors)


def assess_assignments(raw):
    checks = []

    def record(name, measured, passed):
        checks.append(dict(name=name, observed=measured, passed=bool(passed)))

    for name in ("beta", "gamma"):
        value = replay(raw[name]) if name in raw else None
        record(name, value, value and 0 < value["accepted"] < 256 and not value["disagreements"])
    for kind in ("binary", "continuous"):
        for policy in ("source", "matlab", "validated"):
            trials = (
                [raw.get(f"{kind}{d}") for d in range(4)]
                if policy == "source"
                else python_sweeps(kind, policy)
            )
            for depth, value in enumerate(trials):
                name = f"{kind}_{policy}_{depth}"
                if value is None:
                    record(name, None, False)
                elif depth:
                    counts = [0] * 4
                    counts[4 - depth] = 1
                    kept = [policy == "validated" or level < depth for level in (1, 2, 3)]
                    record(name, value, value == {"counts": counts, "kept": kept})
                else:
                    frequencies = np.array(value) / 4000
                    record(
                        name,
                        value,
                        sum(value) == 4000 and np.max(np.abs(frequencies - 0.25)) <= 0.035,
                    )
    return dict(checks=checks)
