"""Study-level recovery spans several independent experiment batches."""

from dataclasses import replace
from pathlib import Path

import pytest

from cdp.experiments import runner
from cdp.experiments.configuration import Experiment
from cdp.experiments.storage import read_json, write_json


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setenv("CDP_HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import run_followup

    exp = Experiment(
        "synthetic_binary",
        [20],
        [1],
        dict(n_iterations=8, burn_in=4, n_predictive=10, n_prior_draws=8),
        storage="minimal",
        checkpoint_interval=2,
    )
    return run_followup, {"first": exp, "second": replace(exp, scenario="synthetic_mar")}


def test_study_continues_assigned_and_unstarted_batches(tmp_path, study, monkeypatch):
    script, experiments = study

    def stop(*args, **kwargs):
        raise KeyboardInterrupt()

    with monkeypatch.context() as m:
        m.setattr(runner, "_dispatch", stop)
        with pytest.raises(KeyboardInterrupt):
            script.execute("demo", experiments)
    [folder] = (tmp_path / "comparisons").glob("demo-*")
    first = read_json(folder / "assigned/first.json")
    assert not (folder / "assigned/second.json").exists()
    assert not (folder / "index.json").exists()
    [key] = read_json(folder.parent / first / "manifest.json")["run_ids"]
    assert read_json(tmp_path / "runs" / key / "status.json")["status"] == "queued"
    script.execute("demo", experiments, 2, resume=folder.name)
    ids = read_json(folder / "index.json")
    assert ids["first"] == first and ids["second"] != first
    runs = sorted((tmp_path / "runs").glob("*/status.json"))
    statuses = [read_json(p) for p in runs]
    assert len(runs) == 2 and all(r["status"] == "completed" for r in statuses)
    script.execute("demo", experiments, resume=folder.name)
    assert sorted((tmp_path / "runs").glob("*/status.json")) == runs
    assert [read_json(p) for p in runs] == statuses
    with pytest.raises(ValueError, match="Changed study"):
        script.execute(
            "demo",
            dict(experiments, second=replace(experiments["second"], seed=724)),
            resume=folder.name,
        )
    write_json(folder / "assigned/second.json", first)
    with pytest.raises(ValueError, match="disagree"):
        script.execute("demo", experiments, resume=folder.name)
    assert sorted((tmp_path / "runs").glob("*/status.json")) == runs


def test_study_attach_logged_batches_and_reject_mismatch(tmp_path, study):
    script, experiments = study
    batch = runner.run_experiment(experiments["first"], tmp_path)
    [key] = read_json(batch / "manifest.json")["run_ids"]
    path = tmp_path / "runs" / key / "status.json"
    before = read_json(path)
    folder = tmp_path / "comparisons" / "demo-old"
    logfile = tmp_path / "old.log"
    logfile.write_text(f"{folder}/index.json\nStarted first {batch.name}\n")
    with pytest.raises(ValueError, match="different study"):
        script.execute("demo", experiments, resume="demo-other", recover_log=logfile)
    with pytest.raises(ValueError, match="configuration changed"):
        script.execute(
            "demo",
            dict(experiments, first=experiments["second"]),
            resume=folder.name,
            recover_log=logfile,
        )
    assert not (folder / "plan.json").exists()
    script.execute("demo", experiments, resume=folder.name, recover_log=logfile)
    assert read_json(folder / "index.json")["first"] == batch.name
    assert read_json(path) == before
    assert len(list((tmp_path / "runs").glob("run-*"))) == 2


def test_recovery_digest_includes_both_streams_and_complete_states(study, cfg, data, tmp_path):
    from verify_grid_recovery import capture, fingerprints

    from cdp.distributions.priors import Priors
    from cdp.experiments.checkpoint import Checkpoints, _read
    from cdp.inference.sampler import Chain

    chain = Chain.create(data, cfg, Priors.estimate(data, cfg), 0)
    chain.run(until=5)
    before = capture(chain)
    checkpoint = Checkpoints(tmp_path).save(chain)
    assert before == fingerprints(*_read(checkpoint))
    chain.rng.random()
    assert before["rng"] != capture(chain)["rng"]
    chain.predictive_rng.random()
    assert before["predictive_rng"] != capture(chain)["predictive_rng"]
    meta, arrays = _read(checkpoint)
    arrays["mean"][0, 0] += 1.0
    assert before != fingerprints(meta, arrays)
