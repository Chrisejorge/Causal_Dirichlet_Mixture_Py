"""Run the explicitly separated policy and mixing studies in docs/validation.md."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import yaml

from cdp.experiments.configuration import BENCHMARKS, load_config
from cdp.experiments.runner import _exclusive, resume_batch, run_experiment
from cdp.experiments.storage import identity, preserve_json, read_json, storage_root, unique_id

ROOT = Path(__file__).resolve().parents[1] / "configs"


def cases(study):
    if study in ("parent", "parent_panel"):
        config = load_config(ROOT / "experiments/validation_scenario3.yaml")
        model = yaml.safe_load((ROOT / "models/extended.yaml").read_text())
        model.update(new_leaf="conditional", parent_move_interval=10)
        if study == "parent":
            yield "block", replace(config, model=model)
            yield "block_one_path", replace(config, model={**model, "initial_clusters": [1, 1, 1]})
        else:
            config = replace(config, replicates=list(range(4, 11)), jobs=3)
            yield "block", replace(config, model=model)
            yield "conditional", replace(config, model={**model, "parent_move_interval": 0})
    elif study == "sizes":
        # Operational checks on every original input, separate from the scored panel.
        for name in BENCHMARKS[:3]:
            budget = load_config(ROOT / f"experiments/{name}.yaml")
            grid = load_config(ROOT / f"experiments/paper_{name}.yaml")
            yield (
                name,
                replace(
                    budget,
                    sizes=grid.sizes,
                    replicates=grid.replicates,
                    jobs=grid.jobs,
                    model={**budget.model, "backend": "numba"},
                ),
            )
    elif study in ("paired", "launchers", "sample_sizes"):
        supplement = study == "sample_sizes"
        workflows = ("scenario3", "scenario1", "scenario1_mar") if supplement else BENCHMARKS[:3]
        for name in workflows:
            config = load_config(ROOT / f"experiments/paper_{name}.yaml")
            launcher = 1000 if name == "scenario3" else 100
            if supplement:
                # This study complements the earlier paired launcher sizes. Run the
                # slowest inputs first and keep each policy in an independent batch.
                sizes = sorted(set(config.sizes) - {launcher}, reverse=True)
                jobs = 10
            elif study == "paired":
                sizes = [250 if name == "scenario3" else 100]
                jobs = 1
            else:
                sizes, jobs = [launcher], 5
            for policy in ("validated", "matlab"):
                yield (
                    f"{name}_{policy}",
                    replace(
                        config,
                        sizes=sizes,
                        replicates=[1] if study == "paired" else config.replicates,
                        jobs=jobs,
                        model={**config.model, "backend": "numba", "policy": policy},
                    ),
                )
    else:
        model = yaml.safe_load((ROOT / "models/extended.yaml").read_text())
        if study == "single_start":
            model["initial_clusters"] = [1, 1, 1]
        names = {
            "extended": BENCHMARKS,
            "conditional": [
                "scenario3",
                "synthetic_binary",
                "synthetic_mar",
                "synthetic_continuous",
            ],
            "single_start": ["scenario3"],
            "panel": ["scenario3", *(n for n in BENCHMARKS if n != "scenario3")],
        }[study]
        for name in names:
            config = load_config(ROOT / f"experiments/validation_{name}.yaml")
            if study == "conditional":
                model["new_leaf"] = "conditional"
                if name != "scenario3":
                    config = replace(config, replicates=[1], jobs=1)
            if study == "panel":
                ids = range(4, 11) if config.reference else range(6, 26)
                config = replace(config, replicates=list(ids), jobs=4)
            yield name, replace(config, model=model)


def validate_batch(directory, label, experiment, key):
    """Verify a planned batch against the current experiment before restoring it."""
    if not isinstance(key, str) or not key.startswith("batch-") or Path(key).name != key:
        raise ValueError(f"Invalid batch ID for {label}")
    path = directory.parent / key
    if read_json(path / "manifest.json")["batch_id"] != key:
        raise ValueError(f"Wrong manifest for {label}")
    cfg = yaml.safe_load((path / "experiment.yaml").read_text())
    if identity(cfg) != identity(experiment.as_dict()):
        raise ValueError(f"Experiment configuration changed for {label}")
    return path


def attach_started(directory, experiments, log):
    """One-time recovery of a run from before per-batch receipts existed."""
    lines = Path(log).read_text().splitlines()
    if not lines or Path(lines[0]) != directory / "index.json":
        raise ValueError("Log belongs to a different study")
    found = {}
    for line in lines[1:]:
        if line.startswith("Started "):
            _, label, key = line.split()
            if label not in experiments or label in found or key in found.values():
                raise ValueError(f"Unexpected or duplicate batch in log for {label}")
            validate_batch(directory, label, experiments[label], key)
            found[label] = key
    if not found:
        raise ValueError("No started batches in the recovery log")
    for label, key in found.items():
        preserve_json(directory / "assigned" / (label + ".json"), key)


def run(case):
    label, experiment, directory = case
    receipt = directory / "assigned" / (label + ".json")
    home = directory.parent.parent

    def register(key, meta):
        # Persist each ID before execution. Parallel batches have separate receipts.
        preserve_json(receipt, key)
        print("Started", label, key, flush=True)

    if receipt.exists():
        batch = directory.parent / read_json(receipt)
        previous = batch / "summary.json"
        result = read_json(previous) if previous.exists() else None
        if (
            not result
            or result.get("planning_error")
            or [row["run_id"] for row in result["runs"]]
            != read_json(batch / "manifest.json")["run_ids"]
            or any(row["status"] != "completed" for row in result["runs"])
        ):
            print("Resuming", label, batch.name, flush=True)
            result = resume_batch(home, batch.name)
        else:
            print("Already complete", label, batch.name, flush=True)
    else:
        batch = run_experiment(experiment, home, progress=register)
        result = read_json(batch / "summary.json")
    print("Finished", label, batch.name, result["groups"], flush=True)
    return label, batch.name, all(row["status"] == "completed" for row in result["runs"])


def execute(study, experiments, parallel_batches=1, resume=None, recover_log=None):
    store = storage_root() / "comparisons"
    if parallel_batches < 1:
        raise ValueError("Expected at least one batch worker")
    if resume is None:
        if recover_log is not None:
            raise ValueError("--recover-log requires --resume")
        directory = store / unique_id(study)
        directory.mkdir(parents=True)
    else:
        if not resume.startswith(study + "-") or Path(resume).name != resume:
            raise ValueError("Invalid study ID")
        directory = store / resume
        if recover_log is not None:
            directory.mkdir(exist_ok=True, parents=True)
        elif not (directory / "plan.json").exists():
            raise ValueError("Unknown study. Older interrupted studies require --recover-log")
    output = directory / "index.json"
    with _exclusive(directory / "study.lock", "Study"):
        plan = {name: exp.as_dict() for name, exp in experiments.items()}
        plan_file = directory / "plan.json"
        if plan_file.exists() and identity(read_json(plan_file)) != identity(plan):
            raise ValueError("Changed study configuration")
        if recover_log is not None:
            attach_started(directory, experiments, recover_log)
        assigned = {p.stem: read_json(p) for p in (directory / "assigned").glob("*.json")}
        if output.exists() and read_json(output) != assigned:
            raise ValueError("Study index and assigned batches disagree")
        if assigned.keys() - experiments.keys() or len(assigned) != len(set(assigned.values())):
            raise ValueError("Unknown or duplicate assigned batch")
        for label, key in assigned.items():
            validate_batch(directory, label, experiments[label], key)
        preserve_json(plan_file, plan)
        print(output, flush=True)
        inputs = [(label, cfg, directory) for label, cfg in experiments.items()]
        if parallel_batches > 1:
            with ProcessPoolExecutor(
                parallel_batches, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                records = list(pool.map(run, inputs))
        else:
            records = list(map(run, inputs))
        preserve_json(output, {name: key for name, key, _ in records})
        if not all(ok for _, _, ok in records):
            raise SystemExit("Some fits failed. Inspect the batch ledgers.")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study",
        choices=(
            "sizes",
            "paired",
            "launchers",
            "sample_sizes",
            "extended",
            "single_start",
            "panel",
            "conditional",
            "parent",
            "parent_panel",
        ),
    )
    parser.add_argument("--parallel-batches", type=int, default=1)
    parser.add_argument(
        "--resume", metavar="STUDY_ID", help="Resume assigned batches and finish unstarted ones"
    )
    parser.add_argument(
        "--recover-log",
        type=Path,
        help="Recover the printed batch IDs from an older interrupted study",
    )
    args = parser.parse_args()
    execute(
        args.study, dict(cases(args.study)), args.parallel_batches, args.resume, args.recover_log
    )


if __name__ == "__main__":
    main()
