from dataclasses import replace

import numpy as np
import pytest

from cdp.data.preprocessing import prepare_data
from cdp.distributions.priors import Priors
from cdp.experiments.checkpoint import CheckpointError, Checkpoints, IncompatibleCheckpoint
from cdp.inference.sampler import Chain
from cdp.model import fit_dataset


@pytest.mark.parametrize(
    "kind,missing,policy",
    [
        ("binary", False, "validated"),
        ("continuous", False, "validated"),
        ("binary", True, "validated"),
        ("binary", True, "matlab"),
    ],
)
def test_resume_exact(tmp_path, cfg, inputs, kind, missing, policy):
    cfg = replace(cfg, outcome_type=kind, effect_interval=2, policy=policy, n_chains=2)
    if missing:
        inputs["X"][::4] = np.nan
    data = prepare_data(**inputs, config=cfg)
    reference = fit_dataset(data, cfg)
    store = Checkpoints(tmp_path, interval=2, full_directory=tmp_path / "full")

    class Interrupt(KeyboardInterrupt):
        pass

    def interrupt(chain):
        if chain.chain_id == 1 and chain.iteration == 8:
            raise Interrupt()

    store.on_progress = interrupt
    with pytest.raises(Interrupt):
        fit_dataset(data, cfg, checkpoint=store)
    assert [len(store.files(i)) for i in (0, 1)] == [2, 2]
    store = Checkpoints(tmp_path, interval=2, resume=True, full_directory=tmp_path / "full")
    actual = fit_dataset(data, cfg, checkpoint=store)
    for key in ("trace", "acceptance", "effects", "imputation_mean", "imputation_last"):
        np.testing.assert_array_equal(getattr(reference, key), getattr(actual, key))
    assert len(list((tmp_path / "full").rglob("*.npz"))) == len(cfg.effect_iterations) * 2


def test_corruption_and_identity(tmp_path, data, cfg):
    prior = Priors.estimate(data, cfg)
    c = Chain.create(data, cfg, prior, 0)
    store = Checkpoints(tmp_path, interval=2, resume=True)
    c.run(until=8, callback=store)
    a, b = store.files(0)
    assert a.name.startswith("000000000008")
    assert b.name.startswith("000000000006")
    with pytest.raises(IncompatibleCheckpoint, match="config"):
        store.restore(Chain.create(data, replace(cfg, random_state=99), prior, 0))
    altered = data.working_copy()
    altered.x[0, 1] += 1
    with pytest.raises(IncompatibleCheckpoint, match="data"):
        store.restore(Chain.create(altered, cfg, prior, 0))
    a.write_bytes(b"truncated")
    restored = Chain.create(data, cfg, prior, 0)
    with pytest.warns(RuntimeWarning, match="Checksum"):
        store.restore(restored)
    assert restored.iteration == 6
    restored.run()
    c.run()
    np.testing.assert_array_equal(restored.effects, c.effects)
    b.write_bytes(b"broken")
    with pytest.raises(CheckpointError, match="No valid"):
        store.restore(Chain.create(data, cfg, prior, 0))


def test_valid_digest_cannot_hide_semantic_damage(tmp_path, data, cfg):
    from cdp.experiments.storage import read_npz, sha256, write_npz

    prior = Priors.estimate(data, cfg)
    chain = Chain.create(data, cfg, prior, 0)
    store = Checkpoints(tmp_path, interval=2, resume=True)
    chain.run(until=8, callback=store)
    latest, previous = store.files(0)
    payload = read_npz(latest)
    payload["counts"][2, 0] += 1
    write_npz(latest, **payload)
    damaged = latest.with_name(f"{8:012d}-{sha256(latest)}.npz")
    latest.rename(damaged)
    recovered = Chain.create(data, cfg, prior, 0)
    with pytest.warns(RuntimeWarning, match="count mismatch"):
        store.restore(recovered)
    assert recovered.iteration == 6
    assert previous.exists()
    assert not damaged.exists() and damaged.with_suffix(".npz.corrupt").is_file()
    recovered.run(callback=store)
    chain.run()
    reference = store.files(0)
    assert [int(f.name.split("-")[0]) for f in reference] == [12, 10]
    np.testing.assert_array_equal(chain.effects, recovered.effects)


def test_atomic_write_failure_preserves_previous_generation(tmp_path):
    from cdp.experiments.storage import atomic_file

    path = tmp_path / "status.json"
    path.write_bytes(b"original")
    with pytest.raises(OSError):
        with atomic_file(path) as stream:
            stream.write(b"partial")
            raise OSError("interrupted write")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_full_snapshot_uses_the_correct_compact_slots(tmp_path, inputs, cfg):
    """All parameter lookups through exported labels must match the live chain by subject."""
    from cdp.experiments.storage import read_npz

    cfg = replace(cfg, outcome_type="continuous", parent_move_interval=1, effect_interval=2)
    inputs["X"][::3] = np.nan
    data = prepare_data(**inputs, config=cfg)
    prior = Priors.estimate(data, cfg)
    chain = Chain.create(data, cfg, prior, 0)
    store = Checkpoints(tmp_path / "checkpoints", 3, full_directory=tmp_path / "states")
    for i in range(1, cfg.n_iterations + 1):
        chain.step()
        store(chain)
        path = tmp_path / "states" / "chain-000" / f"{i:012d}.npz"
        if i not in cfg.effect_iterations:
            assert not path.exists()
            continue
        snap = read_npz(path)
        state = chain.state
        for level, keys in enumerate((("beta", "sigma2"), ("gamma",), ("pi", "mean", "variance"))):
            compact = snap["z"][:, level]
            np.testing.assert_array_equal(np.unique(compact), np.arange(state.sizes[level]))
            for key in keys:
                np.testing.assert_array_equal(
                    snap[key][compact], getattr(state, key)[state.z[:, level]]
                )
        np.testing.assert_array_equal(snap["imputed"], chain.data.x[chain.data.mask])
        np.testing.assert_array_equal(snap["alpha"], state.alpha)


@pytest.mark.parametrize(
    "damage",
    [
        "posterior_position",
        "trace",
        "invalid_count",
        "invalid_binary",
        "shape",
        "extra",
        "rng",
        "label",
    ],
)
def test_inconsistent_checkpoint_leaves_fresh_chain_unchanged(tmp_path, inputs, cfg, damage):
    """Exercise actual disk recovery even when a malformed payload has a matching file hash."""
    import json

    from cdp.experiments.storage import read_npz, sha256, write_npz

    inputs["X"][0, :] = np.nan
    data = prepare_data(**inputs, config=cfg)
    prior = Priors.estimate(data, cfg)
    original = Chain.create(data, cfg, prior, 0)
    store = Checkpoints(tmp_path, interval=2, resume=True)
    original.run(until=6)
    path = store.save(original)
    values = read_npz(path)
    meta = json.loads(str(values["metadata"]))
    if damage == "posterior_position":
        meta["position"] += 1
    elif damage == "trace":
        values["trace"][-1, -1] += 0.5
    elif damage == "invalid_count":
        values["acceptance"][0, 0] = [2, 1]
    elif damage == "invalid_binary":
        values["imputed"][0] = 0.1
    elif damage == "shape":
        values["effects"] = values["effects"][:-1]
    elif damage == "extra":
        values["redundant"] = np.array([0])
    elif damage == "rng":
        meta["predictive_rng"]["bit_generator"] = "incorrect"
    elif damage == "label":
        values["z"][0, 1] = -1
    values["metadata"] = np.array(json.dumps(meta))
    write_npz(path, **values)
    path.rename(path.with_name(f"{6:012d}-{sha256(path)}.npz"))
    fresh = Chain.create(data, cfg, prior, 0)
    initial = Chain.create(data, cfg, prior, 0)
    with pytest.raises(CheckpointError, match="No valid checkpoint"):
        store.restore(fresh)
    assert fresh.iteration == fresh.position == 0
    assert initial.rng.bit_generator.state == fresh.rng.bit_generator.state
    assert initial.predictive_rng.bit_generator.state == fresh.predictive_rng.bit_generator.state
    for x, y in zip(initial.state, fresh.state, strict=True):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(fresh.data.x, data.x)
    for key in ("trace", "acceptance", "effects", "imputed_sum"):
        np.testing.assert_array_equal(getattr(fresh, key), getattr(initial, key))
