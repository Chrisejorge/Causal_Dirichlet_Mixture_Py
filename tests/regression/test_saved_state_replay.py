"""Check translation between global slots and the reference's parent-local indices."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import replay_reference

    return replay_reference


def test_local_sibling_labels(replay):
    # None of the occupied global node sets are consecutive or ordered by ancestry.
    z = np.array([[6, 1, 0], [2, 5, 4], [6, 1, 0], [2, 3, 3], [2, 3, 2], [6, 4, 5], [6, 1, 6]])
    local, (theta, psi, omega) = replay.local_labels(z)
    np.testing.assert_array_equal(theta, [2, 6])
    np.testing.assert_array_equal(psi, [3, 5, 1, 4])
    np.testing.assert_array_equal(omega, [2, 3, 4, 0, 6, 5])
    np.testing.assert_array_equal(
        local, [[2, 1, 1], [1, 2, 1], [2, 1, 1], [1, 1, 2], [1, 1, 1], [2, 2, 1], [2, 1, 2]]
    )
    counts = {
        "root": np.array([[3], [4]]),
        "child": np.array([[2, 1], [3, 1]]),
        "leaf": np.array([[[1, 1], [1, 0]], [[2, 1], [1, 0]]]),
    }
    replay.check_counts(local, counts, tuple(counts))
    counts["leaf"][1, 0] = [1, 2]
    with pytest.raises(AssertionError):
        replay.check_counts(local, counts, tuple(counts))


def test_sparse_predictive_draws(replay):
    """Three simulated paths with holes and a repeated subject on one path."""
    raw = dict(
        z_mc=np.array([[4, 2, 1], [1, 2, 3], [4, 2, 1], [4, 4, 2]]),
        beta_coeff_mc=np.arange(4)[:, None],
        gamma_coeff_mat=np.arange(16).reshape(4, 4, 1),
    )
    for key in ("pi", "mean", "var"):
        raw["x_" + key + "_param_mat"] = np.arange(48).reshape(4, 4, 3, 1)
    mix = replay.from_capture(raw, np.ones(3), False)
    np.testing.assert_array_equal(mix.beta[:, 0], [0, 3])
    np.testing.assert_array_equal(mix.gamma[:, 0], [1, 13, 15])
    for arr in (mix.pi, mix.mean, mix.variance):
        np.testing.assert_array_equal(arr[:, 0], [5, 39, 46])
    np.testing.assert_allclose(
        mix.table.mass[:3], [1 / 5 * 1 / 2 * 1 / 2, 3 / 5 * 2 / 4 * 2 / 3, 3 / 5 * 1 / 4 * 1 / 2]
    )
    assert mix.table.mass.sum() == pytest.approx(1.0)
    legacy = replay.from_capture(raw, np.ones(3), True)
    np.testing.assert_allclose(legacy.table.mass[:3] / mix.table.mass[:3], [4, 9, 4])
    np.testing.assert_array_equal(legacy.table.mass[3:], mix.table.mass[3:])


@pytest.mark.parametrize("engine", ["octave", "matlab"])
def test_export_does_not_change_arithmetic(replay, tmp_path, engine):
    ref = tmp_path / "source"
    tmp = tmp_path / "tmp"
    (ref / "effect").mkdir(parents=True)
    tmp.mkdir()
    original = b"Njs_mc = zeros(k_mc,0);\nnew_psi_rd = a - b;"
    for name in ("binary", "continuous"):
        (ref / "effect" / f"compute_effect_{name}.m").write_bytes(original)
    edits = replay.prepare_copies(ref, tmp, engine)
    expected = original if engine == "matlab" else original.replace(b"k_mc,0", b"k_mc,1")
    for name, edit in edits.items():
        file = tmp / (name + ".m")
        assert file.read_bytes() == expected + replay.EXPORT.encode()
        assert (ref / "effect" / file.name).read_bytes() == original
        assert edit["export_sha256"] == replay.sha256(file)


def test_control_subtraction_loses_dominant_component(replay):
    from control_precision import decimal_control

    from cdp.config import ModelConfig
    from cdp.effects.integration import PriorDraws, conditional_means

    # The first group's X density is exp(50) times the second's at x=0.
    # Its control probability is about exp(-50), vs 1/2 for the second group.
    # Conditional weights are thus 2:1 up to negligible 1e-20 corrections.
    capture = dict(
        z_mc=np.array([[1, 1, 1], [2, 1, 1]]),
        X_mc=np.array([[0.0], [0.0]]),
        Njs_mc=np.ones(2),
        Nljs_mc=np.ones(2),
        Nhljs_mc=np.ones(2),
        gamma_coeff_mat=np.array([[[50.0, 0.0]], [[0.0, 0.0]]]),
        beta_coeff_mc=np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        x_pi_param_mat=np.empty((2, 1, 1, 0)),
        x_mean_param_mat=np.array([0.0, 10.0]).reshape(2, 1, 1, 1),
        x_var_param_mat=np.ones((2, 1, 1, 1)),
    )
    draws = PriorDraws(np.zeros((1, 3)), np.zeros((1, 2)))
    alpha = np.full(3, 1e-50)
    payload = dict(
        p1=0,
        binary=0,
        a0=1,
        b0=1,
        mu0=0,
        nu0=2,
        tau0=1,
        c0=0.5,
        alpha=alpha,
        prior_gamma=draws.gamma,
        prior_beta=draws.beta,
    )
    expected = decimal_control(capture, 0, payload)
    assert expected["lost_mass"] == pytest.approx(2 / 3, abs=1e-12)
    assert float(expected["value"]) == pytest.approx(2.0, abs=1e-12)
    mix = replay.from_capture(capture, alpha, True)
    for policy in ("validated", "matlab"):
        result = conditional_means(
            capture["X_mc"], mix, draws, ModelConfig(outcome_type="continuous", policy=policy)
        )
        np.testing.assert_allclose(result[:, 0], 2.0, atol=1e-12, rtol=0)


def test_control_check_changes_only_occupied_complement(replay, tmp_path):
    directory = tmp_path / "effect"
    directory.mkdir()
    output = tmp_path / "scratch"
    output.mkdir()
    raw = b"Njs_mc = zeros(k_mc,0);\nf0t0_mc = mean(1-tmp,2);\ntmpht0x = 1 - prob_t;"
    for kind in ("binary", "continuous"):
        (directory / f"compute_effect_{kind}.m").write_bytes(raw)
    edits = replay.prepare_copies(tmp_path, output, "octave", True)
    for name in edits:
        origin = (directory / (name + ".m")).read_bytes()
        changed = (output / (name + ".m")).read_bytes()
        assert origin == raw
        assert changed == (
            b"Njs_mc = zeros(k_mc,1);\nf0t0_mc = mean(1-tmp,2);\n"
            b"tmpht0x = expit(-(X_matrix_mc * tmpcoeff'));" + replay.EXPORT.encode()
        )
