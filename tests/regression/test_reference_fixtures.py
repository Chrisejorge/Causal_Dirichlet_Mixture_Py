"""No interpreter or checkout is needed for these reference harness checks."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

RUNTIME = run_path(str(Path(__file__).resolve().parents[2] / "scripts/check_reference_runtime.py"))


@pytest.mark.parametrize("counts", [[3, 2], [45, 35], [2, 5], [1, 999]])
@pytest.mark.parametrize("power", [1, 3])
def test_predictive_comparison(counts, power):
    expected = RUNTIME["hand_effects"](counts, power)
    measured = RUNTIME["policy_effects"](counts, power == 3)
    assert measured == pytest.approx(expected, abs=1e-12)


def test_runtime_targets():
    # Two occupied paths, common X density, two different propensities.
    result = RUNTIME["policy_effects"]([3, 2], False)
    np.testing.assert_allclose([result[name] for name in ("rd", "rr", "ate")], [0.5, 42 / 17, 2.7])
    assert RUNTIME["expectation"](1) == pytest.approx(0.8716057754, abs=1e-9)
    assert RUNTIME["expectation"](2) == pytest.approx(0.8329703301, abs=1e-9)
    assert RUNTIME["likelihoods"]() == pytest.approx(
        {"ll_binary": -17.72124889757141, "ll_continuous": -22.293023336870036}, abs=1e-10
    )


def test_octave_temporary_copy_changes_one_allocation_only(tmp_path):
    src = tmp_path / "effect"
    src.mkdir()
    dest = tmp_path / "scratch"
    dest.mkdir()
    before = b"other = zeros(k_mc,0);\nNjs_mc = zeros(k_mc,0);\nmore();\n"
    after = b"other = zeros(k_mc,0);\nNjs_mc = zeros(k_mc,1);\nmore();\n"
    for kind in ("binary", "continuous"):
        (src / f"compute_effect_{kind}.m").write_bytes(before)
    edits = RUNTIME["preallocate"](tmp_path, dest)
    assert len(edits) == 2
    for name, edit in edits.items():
        assert (src / f"{name}.m").read_bytes() == before
        assert Path(edit["path"]).read_bytes() == after
        assert edit["source_sha256"] != edit["temporary_sha256"]
    for bad in (after, before * 2):
        (src / "compute_effect_binary.m").write_bytes(bad)
        with pytest.raises(ValueError, match="Unexpected"):
            RUNTIME["preallocate"](tmp_path, dest)


ASSIGN = run_path(str(Path(__file__).resolve().parents[2] / "scripts/assignment_checks.py"))


@pytest.mark.parametrize("kind", ["binary", "continuous"])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_assignment_suffix_at_forced_singletons(kind, depth):
    """Force a new branch at one level. Inspect every affected row after a full sweep."""
    from cdp.clustering.assignment import sweep

    for policy in ("matlab", "validated"):
        data, cfg, priors, state = ASSIGN["two_subjects"](kind, policy, depth)

        def values(status):
            return [
                matrix[status.z[:, level]].copy()
                for level, matrix in enumerate((status.beta, status.gamma, status.pi))
            ]

        before = values(state)
        sweep(state, data, priors, cfg, np.random.default_rng(7321))
        state.validate()
        assert state.sizes.tolist() == [1] * (depth - 1) + [2] * (4 - depth)
        for level, (x, y) in enumerate(zip(before, values(state), strict=True), 1):
            if level < depth or policy == "validated":
                np.testing.assert_array_equal(x, y)
            else:
                assert not np.any(np.isin(x[:, 0], y[:, 0]))


def test_replay_rejects_a_wrong_record():
    # Balanced responses and zero prior center ensure the proposal has density
    # ratio near one-half. A uniform of 0.01 accepts and 0.99 rejects.
    trials = {
        "design": [[1], [1]],
        "y": [0, 1],
        "current": [0.0],
        "center": [0.0],
        "moves": [[1.5, 0.01, 1.5], [1.5, 0.99, 0]] * 128,
    }
    assert ASSIGN["replay"](trials) == {"accepted": 128, "disagreements": 0}
    trials["moves"][0] = [1.5, 0.01, 0]
    assert ASSIGN["replay"](trials) == {"accepted": 128, "disagreements": 1}
