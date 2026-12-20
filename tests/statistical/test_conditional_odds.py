"""Check the independent diagnostic used for the 84-covariate study."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

ODDS = run_path(str(Path(__file__).resolve().parents[2] / "scripts/partition_odds.py"))


@pytest.mark.statistical
def test_observation_space_checks():
    check = ODDS["self_check"]()
    assert check["max_log_integral_error"] < 1e-8


@pytest.mark.statistical
def test_relabeling_and_forced_root():
    rng = np.random.default_rng(628)
    design = rng.normal(size=(9, 5))
    residual = rng.normal(size=9)
    groups = np.arange(9) % 3
    check = ODDS["conditional_odds"]
    p = check(design, residual, groups)
    q = check(design, residual, np.array([10, 5, 22])[groups])
    assert p["groupings"] == 5
    assert p["p_one"] == pytest.approx(q["p_one"], rel=1e-10)
    assert p["log10_split_odds"] == pytest.approx(q["log10_split_odds"], abs=1e-10)
    forced = check(design, residual, np.zeros(9, dtype=int))
    assert forced["p_one"] == 1 and forced["log10_split_odds"] is None
    with pytest.raises(ValueError, match="treatment groups"):
        check(design, residual, np.arange(9))


@pytest.mark.statistical
def test_integrated_leaf_evidence():
    from scipy.integrate import quad
    from scipy.stats import multivariate_t

    rng = np.random.default_rng(5481)
    x = np.column_stack((rng.integers(2, size=(8, 2)), rng.normal(size=(8, 3))))
    logs = ODDS["prefix_log_evidence"](x, 2)
    for n in range(1, len(x) + 1):

        def mass(k, n=n):
            return quad(lambda q: q**k * (1 - q) ** (n - k), 0, 1)[0]

        expected = sum(np.log(mass(col.sum())) for col in x[:n, :2].T)
        shape = np.eye(n) + 2 * np.ones((n, n))
        expected += sum(multivariate_t.logpdf(col, shape=shape, df=2) for col in x[:n, 2:].T)
        assert logs[n - 1] == pytest.approx(expected, abs=1e-10, rel=1e-10)


def test_local_leaf_alternatives():
    # A binary column under a uniform prior has integrated likelihood
    # 1/12 for (0,1,1), 1/2 for (0), 1/3 for (1,1) and 1/6 for (0,1).
    x = np.array([[0.0], [1.0], [1.0], [0.0], [1.0]])
    groups = np.array([4, 4, 4, 4, 9])
    leaves = np.array([1, 1, 1, 2, 5])
    score = np.arange(5)
    values = ODDS["leaf_alternatives"]
    for c in (0.8, 1.3):
        split, merge = values(x, 1, score, groups, leaves, c)
        # Prior split odds for (1,2) are c/2. Prior merge odds for (3,1) are 3/c.
        np.testing.assert_allclose(10**split, [c, c / 2], rtol=1e-10)
        np.testing.assert_allclose(10**merge, [(3 / c) * (1 / 30) / (1 / 12 * 1 / 2)], rtol=1e-10)
        a, b = values(x, 1, -score, groups + 5, 10 - leaves, c)
        np.testing.assert_allclose(np.sort(split), np.sort(a), atol=1e-10)
        np.testing.assert_allclose(merge, b, atol=1e-10)
    mismatch = ODDS["leaf_disagreement"](np.array([[1, 1, 2], [3, 3, 7], [1, 2, 2]]))
    np.testing.assert_allclose(mismatch, [1 / 3, 1 / 3, 2 / 3])
