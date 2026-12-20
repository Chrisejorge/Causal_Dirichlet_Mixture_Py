from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from cdp import CausalDirichletMixture
from cdp.cli import main
from cdp.experiments.comparison import aggregate
from cdp.experiments.configuration import Experiment, load_config
from cdp.experiments.datasets import COMMIT, inspect_dataset, load_inputs
from cdp.experiments.runner import resume_run, run_experiment
from cdp.experiments.storage import read_json, write_json


@pytest.fixture
def experiment(cfg):
    model = cfg.to_dict()
    model.pop("random_state")
    return Experiment(
        "synthetic_mar", [24], [1, 2], model, jobs=2, storage="minimal", checkpoint_interval=4
    )


def test_cli(tmp_path, experiment, capsys):
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(experiment.as_dict()))

    def cli(*args):
        assert main(["--root", str(tmp_path), *args]) == 0
        return capsys.readouterr().out

    assert "estimated disk" in cli("run", "--config", str(config), "--dry-run")
    assert not (tmp_path / "runs").exists()
    cli("run", "--config", str(config))
    runs = sorted((tmp_path / "runs").iterdir())
    assert len(runs) == 2
    first, second = runs
    assert first.name in cli("list")
    assert "completed" in cli("status", first.name)
    assert "Posterior summaries" in cli("report", first.name)
    assert "completed" in cli("resume", first.name)
    assert Path(cli("compare", first.name, second.name).strip()).exists()
    assert not list((first / "figures").iterdir())
    result = CausalDirichletMixture.load(first).result_
    assert result.info["run_id"] == first.name
    assert result.imputation_mean.shape[1] > 0
    folders = {"logs", "checkpoints", "results", "posterior", "figures"}
    files = {"manifest.json", "environment.json", "status.json", "config.yaml", "report.md"}
    assert folders | files == {p.name for p in first.iterdir()}
    manifest = read_json(first / "manifest.json")
    assert manifest["model_seed"] != read_json(second / "manifest.json")["model_seed"]
    assert "targets" not in manifest and (tmp_path / manifest["source"]["archive"]).is_file()
    assert len(list((first / "checkpoints").rglob("*.npz"))) == 2
    summary = read_json(tmp_path / "comparisons" / manifest["batch_id"] / "summary.json")
    assert summary["groups"][0]["completed"] == 2
    replica = replace(experiment, jobs=1, replicates=[manifest["dataset"]["replicate"]])
    batch = run_experiment(replica, tmp_path)
    new_id = read_json(batch / "manifest.json")["run_ids"][0]
    assert new_id not in (first.name, second.name)
    new = CausalDirichletMixture.load(tmp_path / "runs" / new_id)
    np.testing.assert_array_equal(new.result_.effects, result.effects)


def test_failed_run_and_resume(tmp_path, experiment, monkeypatch):
    from cdp.experiments import runner

    real = runner.fit_dataset

    def failed(*args, **kwargs):
        raise ArithmeticError("intentional test failure")

    monkeypatch.setattr(runner, "fit_dataset", failed)
    batch = run_experiment(replace(experiment, replicates=[1]), tmp_path)
    row = read_json(batch / "summary.json")["runs"][0]
    assert row["status"] == "failed"
    folder = tmp_path / "runs" / row["run_id"]
    log = folder / "logs" / "attempt-001.log"
    assert "intentional test failure" in log.read_text()
    monkeypatch.setattr(runner, "fit_dataset", real)
    settings = (folder / "config.yaml").read_text()
    (folder / "config.yaml").write_text(settings + "\nextra: true\n")
    changed = resume_run(tmp_path, folder.name)
    assert "checksum mismatch" in changed["error"]
    (folder / "config.yaml").write_text(settings)
    assert resume_run(tmp_path, folder.name)["status"] == "completed"
    assert log.exists()
    assert read_json(batch / "summary.json")["groups"][0]["failed"] == 0


def test_invalid_original_is_excluded(tmp_path, experiment):
    path = tmp_path / "truncated.txt"
    path.write_text(("0," * 85 + "0\n") * 256 + "0," * 81 + "0")
    record, arrays = inspect_dataset(path, 1000, 40, 44, False)
    assert arrays is None and not record["valid"] and record["complete_rows"] == 256
    assert "82 fields" in record["errors"][0]
    key = "scen3_n1000_run_ID4"
    record.update(dataset_id=key)
    with pytest.raises(ValueError, match="Invalid dataset"):
        load_inputs(tmp_path, record)
    write_json(
        tmp_path / "datasets" / "original" / "manifest.json",
        dict(commit=COMMIT, datasets={key: record}),
    )
    cfg = Experiment("scenario3", [1000], [4], {})
    directory = run_experiment(cfg, tmp_path)
    result = read_json(directory / "summary.json")
    assert not result["runs"] and result["excluded"] == [record]
    assert not list((tmp_path / "runs").iterdir())


def test_corrupt_dataset(tmp_path, experiment):
    batch = run_experiment(replace(experiment, replicates=[1]), tmp_path)
    run_id = read_json(batch / "manifest.json")["run_ids"][0]
    record = read_json(tmp_path / "runs" / run_id / "manifest.json")["dataset"]
    (tmp_path / "datasets" / record["input"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_inputs(tmp_path / "datasets", record)


def test_paper_budget():
    root = Path(__file__).resolve().parents[2]
    from cdp import ModelConfig

    for name in ("scenario1", "scenario1_mar", "scenario3"):
        exp = load_config(root / f"configs/experiments/paper_{name}.yaml")
        cfg = ModelConfig(**exp.settings(exp.sizes[0], 1)["model"])
        assert list(cfg.effect_iterations) == list(range(2000, 10001, 100))
        assert (cfg.burn_in, cfg.n_auxiliary, cfg.n_prior_draws, cfg.n_predictive) == (
            2000,
            5,
            10000,
            1000,
        )
        assert exp.disk_estimate() > 0 and exp.storage == "standard"


def test_scoring():
    common = dict(
        n=20,
        scenario="synthetic_continuous",
        policy="validated",
        runtime_seconds=1,
        peak_memory_mib=100,
    )
    rows = [dict(**common, status="failed")]
    for estimate in (1.0, 3.0, 5.0):
        rows.append(
            dict(
                **common,
                status="completed",
                scoring=dict(
                    targets={"ate": 2.0},
                    estimates={"ate": dict(median=estimate, width=3.0, covered=estimate <= 3)},
                ),
                metrics={"ate": dict(ess=500.0, rhat=1.0, mcse=0.1)},
            )
        )
    group = aggregate(rows)[0]
    assert group["failure_rate"] == 0.25 and group["runtime_seconds"] == 4
    metrics = group["effects"]["ate"]
    assert metrics["bias"] == 1 and metrics["rmse"] == pytest.approx(np.sqrt(11 / 3))
    assert metrics["coverage"] == pytest.approx(2 / 3) and metrics["empirical_sd"] == 2


def test_lost_writer_and_environment(tmp_path, experiment):
    import fcntl

    from cdp.experiments.runner import current_status

    batch = run_experiment(replace(experiment, replicates=[1]), tmp_path)
    run = read_json(batch / "manifest.json")["run_ids"][0]
    folder = tmp_path / "runs" / run
    path = folder / "status.json"
    status = read_json(path)
    status.update(status="running", finished=None)
    write_json(path, status)
    with (folder / "logs" / "run.lock").open("a") as active:
        fcntl.flock(active, fcntl.LOCK_EX)
        assert current_status(folder)["status"] == "running"
        with pytest.raises(ValueError, match="active"):
            resume_run(tmp_path, run)
    assert current_status(folder)["status"] == "interrupted"
    from cdp.experiments.comparison import batch_report

    assert batch_report(tmp_path, batch.name)["groups"][0]["interrupted"] == 1
    assert read_json(path) == status
    env = folder / "environment.json"
    actual = read_json(env)
    write_json(env, dict(actual, python="changed"))
    assert "environment checksum" in resume_run(tmp_path, run)["error"]
    write_json(env, actual)
    assert resume_run(tmp_path, run)["status"] == "completed"
    assert "lost_writer" in (folder / "logs" / "events.jsonl").read_text()


def test_planning_failure_does_not_leave_orphaned_runs(tmp_path, experiment, monkeypatch):
    from cdp.experiments import runner

    generate = runner.synthetic_record

    def second_fails(home, n, replicate, *args, **kwargs):
        if replicate == 2:
            raise ValueError("Input definition does not match")
        return generate(home, n, replicate, *args, **kwargs)

    monkeypatch.setattr(runner, "synthetic_record", second_fails)
    with pytest.raises(ValueError, match="definition"):
        run_experiment(experiment, tmp_path)
    [batch] = (tmp_path / "comparisons").iterdir()
    assert "definition" in read_json(batch / "manifest.json")["planning_error"]
    assert read_json(batch / "summary.json")["runs"] == []
    assert "ValueError" in (batch / "planning.log").read_text()
    assert "Planning failed" in (batch / "report.md").read_text()
    assert not list((tmp_path / "runs").iterdir())
    with pytest.raises(ValueError, match="Planning failed"):
        runner.resume_batch(tmp_path, batch.name)


def test_targets_remain_separate_and_immutable(tmp_path, experiment, capsys):
    from cdp.experiments.comparison import target_file
    from cdp.experiments.storage import sha256

    setup = replace(experiment, replicates=[1])
    batch = run_experiment(setup, tmp_path)
    run_id = read_json(batch / "manifest.json")["run_ids"][0]
    folder = tmp_path / "runs" / run_id
    manifest = read_json(folder / "manifest.json")
    truth = target_file(tmp_path, manifest["dataset"])
    assert manifest["targets_sha256"] == sha256(truth)
    assert "targets" not in manifest["dataset"]
    stored = (folder / "results/scoring.json").read_bytes()
    old = truth.read_bytes()
    write_json(truth, {"ate": 0.0})
    args = ["--root", str(tmp_path), "report", run_id, "--refresh"]
    assert main(args) == 2
    assert "target checksum" in capsys.readouterr().err
    assert (folder / "results/scoring.json").read_bytes() == stored
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        run_experiment(setup, tmp_path)
    assert read_json(truth) == {"ate": 0.0}
    truth.write_bytes(old)
    (batch / "summary.json").write_text("{}")
    assert main(args) == 0
    assert read_json(batch / "summary.json")["groups"][0]["completed"] == 1


def test_incompatible_and_active_batch(tmp_path, experiment):
    import fcntl

    from cdp.experiments.runner import resume_batch

    setup = replace(experiment, replicates=[1])
    batch = run_experiment(setup, tmp_path)
    with (batch / "batch.lock").open("a") as active:
        fcntl.flock(active, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="active"):
            resume_batch(tmp_path, batch.name)
    manifest = read_json(batch / "manifest.json")
    manifest["run_ids"] *= 2
    write_json(batch / "manifest.json", manifest)
    with pytest.raises(ValueError, match="membership"):
        resume_batch(tmp_path, batch.name)
    with pytest.raises(ValueError, match="Invalid batch"):
        resume_batch(tmp_path, "batch-not/a/path")


def test_source_archive_and_package_identity(tmp_path):
    from zipfile import ZipFile

    from cdp.experiments.provenance import source_info

    first = source_info(tmp_path / "a")
    second = source_info(tmp_path / "b")
    assert first == second
    with ZipFile(tmp_path / "a" / first["archive"]) as bundle:
        assert "src/cdp/inference/sampler.py" in bundle.namelist()
        assert not any(k.endswith(".local.yaml") for k in bundle.namelist())
        if first["dirty"] is not None:
            assert {
                "README.md",
                "pyproject.toml",
                "constraints/py312-linux.txt",
                "examples/binary.py",
            } <= set(bundle.namelist())


def test_full_budget_studies_are_disjoint():
    from runpy import run_path

    cases = run_path(str(Path(__file__).resolve().parents[2] / "scripts/run_followup.py"))["cases"]
    first = dict(cases("launchers"))
    second = dict(cases("sample_sizes"))
    assert first.keys() == second.keys() and len(first) == 6
    for label, launcher in first.items():
        extra = second[label]
        base = load_config(
            Path(__file__).resolve().parents[2]
            / f"configs/experiments/paper_{launcher.scenario}.yaml"
        )
        assert launcher.model == extra.model and extra.model["backend"] == "numba"
        assert extra.model["policy"] == label.rsplit("_", 1)[1]
        assert launcher.seed == extra.seed == base.seed
        assert launcher.replicates == extra.replicates == base.replicates
        assert not set(launcher.sizes).intersection(extra.sizes)
        assert sorted(launcher.sizes + extra.sizes) == base.sizes
        assert base.model == {
            **{k: v for k, v in extra.model.items() if k != "backend"},
            "policy": "matlab",
        }


def test_thesis_budget_preserves_four_covariate_inputs_and_seeds():
    root = Path(__file__).resolve().parents[2] / "configs/experiments"
    original = load_config(root / "thesis_sim7.yaml")
    assert original.sizes == [100] and original.replicates == list(range(1, 11))
    for suffix, policy in (("paper", "matlab"), ("validated", "validated")):
        trial = load_config(root / f"thesis_sim7_{suffix}.yaml")
        assert trial.scenario == original.scenario == "thesis_sim7"
        assert trial.replicates == original.replicates and trial.sizes == original.sizes
        for rep in trial.replicates:
            old, new = (experiment.settings(100, rep) for experiment in (original, trial))
            assert old["data_seed"] == new["data_seed"]
            assert old["model"]["random_state"] == new["model"]["random_state"]
            model = new["model"]
            assert model["policy"] == policy
            assert (model["n_chains"], model["n_iterations"], model["effect_start"]) == (
                1,
                10000,
                2000,
            )
            assert model["n_prior_draws"] == 10000 and model["n_predictive"] == 1000
            assert model["effect_interval"] == 100
            assert model["treatment_move_interval"] == model["parent_move_interval"] == 0


def test_full_cli_refresh_preserves_samples_and_generations(tmp_path, experiment, capsys):
    from cdp.experiments.storage import sha256

    full = replace(experiment, storage="full", replicates=[1], jobs=1, figures=True)
    batch = run_experiment(full, tmp_path)
    (row,) = read_json(batch / "summary.json")["runs"]
    key = row["run_id"]
    fit = tmp_path / "runs" / key
    states = sorted((fit / "posterior/states").rglob("*.npz"))
    assert len(states) == 8
    before = {f: sha256(f) for f in fit.rglob("*.npz")}
    assert (fit / "figures/diagnostics.png").stat().st_size > 1000
    (fit / "report.md").write_text("old")
    assert main(["--root", str(tmp_path), "report", key, "--refresh"]) == 0
    assert "Posterior summaries" in capsys.readouterr().out
    assert {f: sha256(f) for f in fit.rglob("*.npz")} == before
    assert read_json(batch / "summary.json")["runs"] == [row]
    assert main(["--root", str(tmp_path), "resume", batch.name]) == 0
    assert read_json(fit / "status.json")["attempts"] == 1


@pytest.mark.parametrize(
    "setting",
    [
        {"jobs": 0},
        {"storage": "huge"},
        {"figures": 1},
        {"sizes": [24, 24]},
        {"replicates": [1, 1]},
        {"model": {"random_state": 42}},
        {"model": {"outcome_type": "continuous"}},
        {"scenario": "invalid"},
        {"scenario": "scenario3", "sizes": [256]},
    ],
)
def test_experiment_validation(experiment, setting):
    with pytest.raises(ValueError):
        replace(experiment, **setting)


@pytest.mark.parametrize(
    "rows",
    [
        ["0,0,0", "1,nan,1"],
        ["0,1,2", "1,0,1"],
        ["1,0,0", "1,1,1"],
        ["0,1,0", "1,yes,1"],
        ["0,1,0", "1,2,1"],
    ],
)
def test_reference_schema_rejects_numeric_damage(tmp_path, rows):
    file = tmp_path / "two.txt"
    file.write_text("\n".join(rows))
    record, inputs = inspect_dataset(file, 2, 1, 0, True)
    assert not record["valid"] and record["errors"] and inputs is None


def test_integrity_rebuilds_saved_aggregate_metrics(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from check_store import verify_batches, verify_run

    cfg = dict(n_iterations=6, burn_in=2, n_predictive=12, n_prior_draws=6)
    exp = Experiment(
        "synthetic_continuous", [20], [1, 2], cfg, storage="minimal", checkpoint_interval=3
    )
    folder = run_experiment(exp, tmp_path)
    assert verify_batches(tmp_path) == dict(published=1, pending=[], run_count=2, excluded=[])
    seen = set()
    for run in (tmp_path / "runs").glob("run-*"):
        assert verify_run(tmp_path, run, seen) == "completed"
    path = folder / "summary.json"
    doc = read_json(path)
    doc["groups"][0]["effects"]["ate"]["coverage"] += 0.05
    write_json(path, doc)
    with pytest.raises(ValueError, match="aggregate metrics"):
        verify_batches(tmp_path)


def test_integrity_detects_duplicated_run_id(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from check_store import verify_batches

    directory = tmp_path / "comparisons" / "batch-example"
    write_json(
        directory / "manifest.json", dict(batch_id=directory.name, run_ids=["run-one", "run-one"])
    )
    with pytest.raises(ValueError, match="Duplicate run"):
        verify_batches(tmp_path)
