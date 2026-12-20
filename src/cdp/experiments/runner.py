"""Run ledgers, worker isolation and automatic restoration of valid chain generations."""

import fcntl
import hashlib
import json
import multiprocessing
import os
import shutil
import signal
import traceback
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from cdp import __version__
from cdp.config import ModelConfig, check_integer
from cdp.data.preprocessing import prepare_data
from cdp.model import fit_dataset
from cdp.results import peak_memory_mib

from .checkpoint import Checkpoints
from .comparison import batch_report, report, run_path, target_file
from .datasets import load_inputs, reference_record, scenario1_mask
from .provenance import environment, source_info
from .simulation import observed_mar, synthetic_record
from .storage import (
    current_status,
    identity,
    prepare_storage,
    read_json,
    sha256,
    unique_id,
    utcnow,
    write_json,
    write_text,
)

_pool_stop = None


def _start_worker(stop):
    """The parent converts an interrupt to a request shared by the spawned workers."""
    global _pool_stop
    _pool_stop = stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _stop_requested():
    # A killed parent cannot signal workers. Its process sentinel still closes.
    return _pool_stop is not None and (
        not multiprocessing.parent_process().is_alive() or _pool_stop.is_set()
    )


def _event(directory, event, **fields):
    with (directory / "logs" / "events.jsonl").open("a") as log:
        log.write(json.dumps(dict(at=utcnow(), event=event, **fields)) + "\n")


def _plan(home, settings, record, batch_id, source, env):
    run_id = unique_id()
    folder = home / "runs" / run_id
    folder.mkdir()
    for name in ("logs", "checkpoints", "posterior", "results", "figures"):
        (folder / name).mkdir()
    cfg = ModelConfig(**settings["model"])
    manifest = dict(
        schema=1,
        run_id=run_id,
        batch_id=batch_id,
        created=utcnow(),
        source=source,
        dataset=record,
        targets_sha256=sha256(target_file(home, record)),
        model_version=__version__,
        config_sha256=identity(settings),
        scenario=settings["scenario"],
        policy=cfg.policy,
        figures=settings["figures"],
        storage=settings["storage"],
        environment_sha256=identity(env),
        model_seed=cfg.random_state,
        mask_seed=settings["mask_seed"],
        chains=[dict(chain=i, spawn_keys=[[i, s] for s in range(3)]) for i in range(cfg.n_chains)],
    )
    write_json(folder / "manifest.json", manifest)
    write_json(folder / "environment.json", env)
    write_text(folder / "config.yaml", yaml.safe_dump(settings, sort_keys=True))
    write_text(folder / "report.md", f"# {run_id}\n\nQueued.\n")
    write_json(
        folder / "status.json",
        dict(
            status="queued",
            attempts=0,
            runtime_seconds=0.0,
            iterations=[0] * cfg.n_chains,
            manifest_sha256=identity(manifest),
        ),
    )
    _event(folder, "queued")
    return run_id


def _fit_inputs(home, directory, settings, record, cfg):
    inputs = load_inputs(home / "datasets", record)
    kwargs = {}
    description = {"kind": "complete"}
    if settings["mask_seed"] is not None:
        rng = np.random.default_rng(settings["mask_seed"])
        original = settings["scenario"] == "scenario1_mar"
        mask = (scenario1_mask if original else observed_mar)(inputs, rng)
        legacy = original and cfg.matlab
        description = dict(
            kind="simulated",
            method="scenario1_matlab" if original else "observed_TY",
            seed=settings["mask_seed"],
            count=int(mask.sum()),
            mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
            complete_initialization=legacy,
        )
        if legacy:
            kwargs["_simulated_reference_mask"] = mask
        else:
            # Redact before the preprocessing API. No estimator sees the deleted values.
            x = inputs["X"].copy()
            x[mask] = np.nan
            inputs["X"] = x
    data = prepare_data(
        **inputs, config=cfg, binary_covariates=record["binary_covariates"], **kwargs
    )
    metadata = dict(preprocessing=data.metadata(), missingness=description)
    path = directory / "results" / "input.json"
    if path.exists() and read_json(path) != metadata:
        raise ValueError("Prepared data or mask changed")
    write_json(path, metadata)
    return data


def _execute(home, directory, resume):
    status = read_json(directory / "status.json")
    if status["status"] == "completed":
        return status
    if not resume and status["status"] != "queued":
        raise ValueError("Run has already started. Use resume")
    if resume and status["status"] == "running":
        _event(
            directory, "lost_writer", attempt=status["attempts"], iterations=status["iterations"]
        )
    previous = status["runtime_seconds"]
    start = perf_counter()
    status.update(
        status="running",
        started=status.get("started", utcnow()),
        last_started=utcnow(),
        attempts=status["attempts"] + 1,
        pid=os.getpid(),
        finished=None,
        error=None,
    )

    def save_status(chain=None):
        if chain is not None:
            status["iterations"][chain.chain_id] = chain.iteration
        status.update(
            runtime_seconds=previous + perf_counter() - start,
            updated=utcnow(),
            peak_memory_mib=max(status.get("peak_memory_mib") or 0, peak_memory_mib() or 0) or None,
        )
        write_json(directory / "status.json", status)

    save_status()
    _event(directory, "resuming" if resume else "starting", attempt=status["attempts"])
    try:
        manifest = read_json(directory / "manifest.json")
        if manifest["run_id"] != directory.name or identity(manifest) != status["manifest_sha256"]:
            raise ValueError("Run manifest identity mismatch")
        settings = yaml.safe_load((directory / "config.yaml").read_text())
        if identity(settings) != manifest["config_sha256"]:
            raise ValueError("Run configuration checksum mismatch")
        if identity(read_json(directory / "environment.json")) != manifest["environment_sha256"]:
            raise ValueError("Recorded environment checksum mismatch")
        if resume:
            if source_info(home)["package_sha256"] != manifest["source"]["package_sha256"]:
                raise ValueError(
                    "Model source changed. Restore the recorded source before resuming"
                )
            if identity(environment()) != manifest["environment_sha256"]:
                raise ValueError("Incompatible execution environment")
        cfg = ModelConfig(**settings["model"])
        data = _fit_inputs(home, directory, settings, manifest["dataset"], cfg)
        full = directory / "posterior" / "states" if settings["storage"] == "full" else None
        checkpoints = Checkpoints(
            directory / "checkpoints",
            settings["checkpoint_interval"],
            run_identity=status["manifest_sha256"],
            resume=resume,
            full_directory=full,
            on_progress=save_status,
            stop_requested=_stop_requested if _pool_stop is not None else None,
        )
        result = fit_dataset(data, cfg, checkpoint=checkpoints, run_id=directory.name)
        for message in checkpoints.recoveries:
            _event(directory, "recovery", message=message)
        result.save(directory / "posterior")
        report(home, directory, result)
        status.update(status="completed", finished=utcnow(), n_warnings=len(result.warnings))
        save_status()
        _event(directory, "completed", runtime_seconds=status["runtime_seconds"])
        return status
    except BaseException as exc:
        interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit))
        message = f"{type(exc).__name__}: {exc}"
        status.update(
            status="interrupted" if interrupted else "failed", error=message, finished=utcnow()
        )
        write_text(
            directory / "logs" / f"attempt-{status['attempts']:03d}.log", traceback.format_exc()
        )
        write_text(
            directory / "report.md", f"# {directory.name}\n\n{status['status']}\n\n{message}\n"
        )
        save_status()
        _event(directory, status["status"], error=message)
        if interrupted:
            raise
        return status


@contextmanager
def _exclusive(path, kind):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"{kind} is active in another process") from exc
        yield


def execute_run(home, run_id, *, resume=False):
    directory = run_path(home, run_id)
    with _exclusive(directory / "logs" / "run.lock", "Run"):
        return _execute(home, directory, resume)


def _batch_directory(home, batch_id):
    if not batch_id.startswith("batch-") or Path(batch_id).name != batch_id:
        raise ValueError("Invalid batch ID")
    folder = home / "comparisons" / batch_id
    if not (folder / "manifest.json").is_file():
        raise ValueError(f"Batch not found: {batch_id}")
    return folder


def refresh_report(home, run_id):
    """Refresh a completed run and its downstream batch tables under one writer lock."""
    folder = run_path(home, run_id)
    manifest = read_json(folder / "manifest.json")
    directory = _batch_directory(home, manifest["batch_id"])
    with _exclusive(directory / "batch.lock", "Batch"):
        status = read_json(folder / "status.json")
        if manifest["run_id"] != run_id or identity(manifest) != status["manifest_sha256"]:
            raise ValueError("Run manifest identity mismatch")
        if status["status"] != "completed":
            raise ValueError("Only completed runs can be rescored")
        report(home, folder)
        batch_report(home, manifest["batch_id"])


def resume_run(home, run_id):
    manifest = read_json(run_path(home, run_id) / "manifest.json")
    directory = _batch_directory(home, manifest["batch_id"])
    with _exclusive(directory / "batch.lock", "Batch"):
        try:
            status = execute_run(home, run_id, resume=True)
        finally:
            batch_report(home, manifest["batch_id"])
    return status


def _worker(payload):
    if not _stop_requested():
        home, key, resume = payload
        return execute_run(home, key, resume=resume)


def _dispatch(home, ids, jobs, *, resume):
    payloads = [(home, key, resume) for key in ids]
    if jobs == 1 or len(payloads) < 2:
        for payload in payloads:
            _worker(payload)
        return
    count = min(jobs, len(payloads), os.cpu_count() or 1)
    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    with ProcessPoolExecutor(
        count, mp_context=ctx, initializer=_start_worker, initargs=(stop,)
    ) as pool:
        try:
            list(pool.map(_worker, payloads))
        except BaseException:
            # Request cancellation before the executor waits for workers to exit.
            stop.set()
            raise


def resume_batch(home, batch_id):
    """Continue incomplete members of an existing batch without replanning its inputs."""
    directory = _batch_directory(home, batch_id)
    with _exclusive(directory / "batch.lock", "Batch"):
        batch = read_json(directory / "manifest.json")
        if batch.get("planning_error"):
            raise ValueError("Planning failed. Check planning.log and rerun the experiment")
        if batch["batch_id"] != batch_id or len(set(batch["run_ids"])) != len(batch["run_ids"]):
            raise ValueError("Batch manifest ID or membership is invalid")
        jobs = yaml.safe_load((directory / "experiment.yaml").read_text())["jobs"]
        check_integer("jobs", jobs)
        pending = []
        for key in batch["run_ids"]:
            folder = run_path(home, key)
            if read_json(folder / "manifest.json")["batch_id"] != batch_id:
                raise ValueError(f"Run {key} does not belong to {batch_id}")
            status = current_status(folder)["status"]
            if status == "running":
                raise ValueError(f"Run {key} is active in another process")
            if status != "completed":
                pending.append(key)
        try:
            _dispatch(home, pending, jobs, resume=True)
        finally:
            summary = batch_report(home, batch_id)
        return summary


def _batch_inputs(experiment, home, batch):
    """Resolve all inputs before allocating fits, so a failed lookup strands no jobs."""
    inputs = []
    for n in experiment.sizes:
        for replicate in experiment.replicates:
            settings = experiment.settings(n, replicate)
            if experiment.reference:
                record = reference_record(home, experiment.reference, n, replicate)
            else:
                record = synthetic_record(
                    home,
                    n,
                    replicate,
                    settings["data_seed"],
                    experiment.outcome_type,
                    generator="thesis_sim7" if experiment.scenario == "thesis_sim7" else "v1",
                )
            if not record["valid"]:
                batch["excluded"].append(record)
                continue
            # Verify that the scoring file exists before allocating any run IDs.
            target_file(home, record).stat()
            inputs.append((settings, record))
    return inputs


def run_experiment(experiment, root=None, *, progress=None):
    home = prepare_storage(root)
    estimated = experiment.disk_estimate()
    if estimated > shutil.disk_usage(home).free:
        raise OSError(f"Estimated storage of {estimated} bytes exceeds free space")
    batch_id = unique_id("batch")
    directory = home / "comparisons" / batch_id
    directory.mkdir()
    write_text(directory / "experiment.yaml", yaml.safe_dump(experiment.as_dict(), sort_keys=True))
    batch = dict(
        batch_id=batch_id, started=utcnow(), estimated_bytes=estimated, run_ids=[], excluded=[]
    )
    start = perf_counter()
    with _exclusive(directory / "batch.lock", "Batch"):
        try:
            inputs = _batch_inputs(experiment, home, batch)
            source = source_info(home)
            env = environment()
            for settings, record in inputs:
                batch["run_ids"].append(_plan(home, settings, record, batch_id, source, env))
        except BaseException as error:
            batch.update(
                planning_error=f"{type(error).__name__}: {error}",
                finished=utcnow(),
                wall_seconds=perf_counter() - start,
            )
            write_json(directory / "manifest.json", batch)
            write_text(directory / "planning.log", traceback.format_exc())
            batch_report(home, batch_id)
            raise
        write_json(directory / "manifest.json", batch)
        try:
            if progress:
                progress(batch_id, batch)
            _dispatch(home, batch["run_ids"], experiment.jobs, resume=False)
        finally:
            batch.update(finished=utcnow(), wall_seconds=perf_counter() - start)
            write_json(directory / "manifest.json", batch)
            batch_report(home, batch_id)
    return directory
