"""Independent posterior over partitions of fixed psi groups, for Scenario 3 only.

No sampler imports. Concentration priors are Gamma(1, rate=1) and the
response priors are independent N(beta0,4I) and inverse gamma(1, scale=1).
"""

from functools import cache
from math import factorial, prod

import numpy as np
from scipy.integrate import quad
from scipy.special import betaln, logsumexp, roots_legendre
from scipy.stats import multivariate_t


@cache
def exponential_rule(order):
    """Composite Gaussian quadrature on log-rate for an Exp(1) expectation."""
    nodes, weights = roots_legendre(order)
    segments = np.arange(-45, 10)
    log_u = (segments[:, None] + (1 + nodes) / 2).ravel()
    u = np.exp(log_u)
    log_w = np.log(np.tile(weights / 2, len(segments))) + log_u - u
    return u, log_w


def log_partition(sizes, children, order):
    """Prior log mass up to the common product Gamma(n_l) / Gamma(n)."""
    u, log_w = exponential_rule(order)
    theta = len(sizes) * np.log(u) + betaln(u, sum(sizes))
    psi = children * np.log(u) + sum(betaln(u, n) for n in sizes)
    return logsumexp(log_w + theta) + logsumexp(log_w + psi)


def log_response(design, residual, order):
    """Integration in observation space. residual is y minus A times the prior center."""
    u, log_w = exponential_rule(order)
    basis, singular, _ = np.linalg.svd(design, full_matrices=True)
    eigenvalues = np.zeros(len(design))
    eigenvalues[: len(singular)] = 4.0 * singular**2
    norms = (basis.T @ residual) ** 2
    diagonal = 1 / u[:, None] + eigenvalues[None, :]
    logprob = -0.5 * (
        len(design) * np.log(2 * np.pi) + (np.log(diagonal) + norms / diagonal).sum(axis=1)
    )
    return logsumexp(log_w + logprob)


def checked(function, *args):
    low = function(*args, 32)
    high = function(*args, 52)
    error = abs(high - low)
    if not error <= 1e-8:
        raise ArithmeticError(f"{function.__name__} log integral differs by {error:g}")
    return float(high), float(error)


def groupings(n):
    """Restricted growth strings enumerate unlabelled set partitions exactly once."""

    def extend(current):
        if len(current) == n:
            yield current
        else:
            for label in range(2 + max(current)):
                yield from extend((*current, label))

    yield from extend((0,))


def conditional_odds(design, residual, psi):
    """Sum over all possible parents of the given nonempty treatment groups."""
    _, indices, counts = np.unique(psi, return_inverse=True, return_counts=True)
    m = len(counts)
    if not 1 <= m <= 8:
        raise ValueError(f"Require 1 to 8 treatment groups, found {m}")
    errors = []

    @cache
    def response(members):
        selected = np.isin(indices, members)
        value, error = checked(log_response, design[selected], residual[selected])
        errors.append(error)
        return value

    @cache
    def prior(sizes):
        value, error = checked(log_partition, sizes, m)
        errors.append(error)
        return value

    scores = []
    for labels in groupings(m):
        groups = [
            tuple(i for i, owner in enumerate(labels) if owner == j) for j in range(max(labels) + 1)
        ]
        sizes = tuple(sorted(sum(int(counts[i]) for i in part) for part in groups))
        scores.append(prior(sizes) + sum(response(part) for part in groups))
    probability = np.exp(scores - logsumexp(scores))
    if abs(probability.sum() - 1) > 1e-10 or not np.isfinite(probability).all():
        raise ArithmeticError("Posterior over groupings failed normalization")
    # The all-zero string gives a single parent. Keep odds in log units even at P=1.
    return dict(
        groupings=len(scores),
        p_one=float(probability[0]),
        log10_split_odds=float((logsumexp(scores[1:]) - scores[0]) / np.log(10)) if m > 1 else None,
        max_log_integral_error=max(errors),
    )


def self_check():
    """Independent analytic limits before applying the calculation to stored chains."""
    for m, bell in enumerate([1, 2, 5, 15, 52, 203, 877, 4140], 1):
        seq = list(groupings(m))
        assert seq[0] == (0,) * m and len(seq) == len(set(seq)) == bell
    for sizes, children in [((4,), 3), ((2, 2), 3), ((1, 2, 1), 4), ((1, 1, 1, 1), 4)]:
        # Multiply the two original CRP probabilities directly, without log-beta algebra.
        n = sum(sizes)

        def theta(a, sizes=sizes, n=n):
            return (
                np.exp(-a)
                * a ** (len(sizes) - 1)
                * prod(factorial(x - 1) for x in sizes)
                / prod(a + j for j in range(1, n))
            )

        def psi(b, children=children, sizes=sizes):
            return (
                np.exp(-b)
                * b ** (children - len(sizes))
                / prod(b + j for x in sizes for j in range(1, x))
            )

        expected = (
            quad(theta, 0, np.inf, epsabs=1e-13, epsrel=1e-12)[0]
            * quad(psi, 0, np.inf, epsabs=1e-13, epsrel=1e-12)[0]
        )
        np.testing.assert_allclose(
            checked(log_partition, sizes, children)[0],
            np.log(expected * factorial(n - 1)),
            atol=1e-10,
            rtol=0,
        )
    residual = np.linspace(-1, 1, 7)
    expected = multivariate_t.logpdf(residual, shape=np.eye(7), df=2)
    computed, _ = checked(log_response, np.zeros((7, 3)), residual)
    np.testing.assert_allclose(computed, expected, atol=1e-10, rtol=0)
    trial = conditional_odds(np.zeros((7, 3)), residual, [0, 0, 1, 2, 2, 3, 3])
    assert trial["groupings"] == 15 and 0 < trial["p_one"] < 1
    return trial


if __name__ == "__main__":
    print(self_check())


def prefix_log_evidence(x, n_binary):
    """Integrated leaf density for every nonempty prefix under Scenario 3 priors.

    One Beta(1,1) integral per binary column. In each continuous column
    X_1:n is Student t with two df, shape I + 2 11' and location zero.
    This diagnostic deliberately uses no model likelihood or update routine.
    """
    from scipy.special import gammaln

    n = np.arange(1, len(x) + 1).reshape(-1, 1)
    binary = x[:, :n_binary].cumsum(axis=0)
    log_mass = betaln(1 + binary, 1 + n - binary).sum(axis=1)
    observed = x[:, n_binary:]
    quadratic = (observed**2).cumsum(axis=0) - observed.cumsum(axis=0) ** 2 / (0.5 + n)
    front = gammaln(1 + n / 2) - n / 2 * np.log(2 * np.pi) - 0.5 * np.log1p(2 * n)
    return log_mass + (front - (1 + n / 2) * np.log1p(quadratic / 2)).sum(axis=1)


def leaf_alternatives(x, n_binary, score, parents, leaves, alpha):
    """Conditional log10 posterior odds for each ordered split and sibling merge."""
    from itertools import combinations

    from scipy.special import gammaln

    def mass(rows):
        return (
            prefix_log_evidence(x[rows], n_binary)
            + np.log(alpha)
            + gammaln(np.arange(1, len(rows) + 1))
        )

    ids = np.unique(leaves)
    intact = {}
    splits = []
    merges = []
    for leaf in ids:
        rows = np.flatnonzero(leaves == leaf)
        rows = rows[np.argsort(score[rows], kind="stable")]
        before = mass(rows)
        intact[leaf] = before[-1]
        after = mass(rows[::-1])
        splits.extend(before[:-1] + after[-2::-1] - before[-1])
    for parent in np.unique(parents):
        for first, second in combinations(np.unique(leaves[parents == parent]), 2):
            rows = np.flatnonzero((leaves == first) | (leaves == second))
            merges.append(mass(rows)[-1] - intact[first] - intact[second])
    return np.array(splits) / np.log(10), np.array(merges) / np.log(10)


def leaf_disagreement(partitions):
    """Per-chain average fraction of pairs with differing co-membership."""
    left, right = np.triu_indices(partitions.shape[1], k=1)
    together = partitions[:, left] == partitions[:, right]
    return (together[:, None, :] != together[None, :, :]).mean(axis=2).sum(axis=1) / (
        len(together) - 1
    )
