"""Independently replay the interrupted Scenario 3 suffixes and verify both RNG streams."""

import argparse
import hashlib
import json
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from check_store import check
from study_ledger import read_studies
from threadpoolctl import threadpool_limits

from cdp.config import ModelConfig
from cdp.data.preprocessing import prepare_data
from cdp.distributions.priors import Priors
from cdp.experiments.checkpoint import _read, _validate_and_apply
from cdp.experiments.datasets import load_inputs
from cdp.experiments.provenance import environment
from cdp.experiments.storage import (
    identity,
    read_json,
    storage_root,
    unique_id,
    write_json,
    write_text,
)
from cdp.inference.sampler import Chain
from cdp.results import FitResult


def digest(array):
    return {
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "shape": list(array.shape),
        "dtype": array.dtype.str,
    }


def fingerprints(meta, arrays):
    return dict(
        position=meta["position"],
        iteration=meta["iteration"],
        rng=meta["rng"],
        predictive_rng=meta["predictive_rng"],
        values={k: digest(v) for k, v in arrays.items()},
    )


def capture(chain):
    meta = dict(
        position=chain.position,
        iteration=chain.iteration,
        rng=chain.rng.bit_generator.state,
        predictive_rng=chain.predictive_rng.bit_generator.state,
    )
    return fingerprints(
        meta,
        dict(
            **chain.state.arrays(),
            effects=chain.effects[: chain.position],
            trace=chain.trace[: chain.iteration],
            acceptance=chain.acceptance[: chain.iteration],
            imputed=chain.data.x[chain.data.mask],
            imputed_sum=chain.imputed_sum,
        ),
    )


def replay(case):
    run_id, archive, out = case
    start = perf_counter()
    home = storage_root()
    directory = home / "runs" / run_id
    docs = read_json(directory / "manifest.json")
    settings = yaml.safe_load((directory / "config.yaml").read_text())
    check(docs["environment_sha256"] == identity(environment()), "environment")
    check(docs["config_sha256"] == identity(settings), "configuration")
    check(
        docs["scenario"] == "scenario3"
        and docs["dataset"]["n"] == 3000
        and docs["mask_seed"] is None,
        "study identity",
    )
    cfg = ModelConfig(**settings["model"])
    data = prepare_data(
        **load_inputs(home / "datasets", docs["dataset"]),
        config=cfg,
        binary_covariates=docs["dataset"]["binary_covariates"],
    )
    before, at_stop = sorted((archive / run_id).glob("*.npz"))
    meta, arrays = _read(before)
    with threadpool_limits(limits=1, user_api="blas"):
        prior = Priors.estimate(data, cfg)
        chain = Chain.create(data, cfg, prior, 0)
        _validate_and_apply(chain, meta, arrays, identity(docs))
        check(capture(chain) == fingerprints(meta, arrays), "older checkpoint changed")
        # Continue the older generation through the checkpoint used for recovery.
        # Observe this boundary without restoring it or reseeding either stream.
        checkpoint, original = _read(at_stop)
        chain.run(until=checkpoint["iteration"])
        check(capture(chain) == fingerprints(checkpoint, original), "disagreement at interruption")
        chain.run()
        check(chain.iteration == 10000 and chain.position == 81, "incomplete replay")
        result = dict(
            run_id=run_id,
            policy=cfg.policy,
            start=meta["iteration"],
            boundary=checkpoint["iteration"],
            old=before.name,
            new=at_stop.name,
            after=capture(chain),
            seconds=perf_counter() - start,
        )
    write_json(out / "replays" / (run_id + ".json"), result)
    print(
        run_id,
        result["start"],
        result["boundary"],
        chain.iteration,
        f"{result['seconds']:.2f}s",
        flush=True,
    )


def compare(home, archive, out, keys):
    overview = read_json(out / "inputs.json")
    check(
        overview["interruption"] == identity(read_json(archive / "manifest.json")),
        "archived interruption",
    )
    check(sorted(keys) == sorted(overview["runs"]), "replay IDs")
    rows = []
    for key in keys:
        item = read_json(out / "replays" / (key + ".json"))
        run = home / "runs" / key
        status = read_json(run / "status.json")
        check(
            status["status"] == "completed" and status["attempts"] == 2,
            "incomplete or repeated resume",
        )
        original = read_json(archive / key / "status.json")
        check(status["manifest_sha256"] == original["manifest_sha256"], "run identity")
        check(original["iterations"] == [item["boundary"]], "progress at stop")
        history = [
            json.loads(line) for line in (run / "logs/events.jsonl").read_text().splitlines()
        ]
        check(
            [e["event"] for e in history]
            == ["queued", "starting", "lost_writer", "resuming", "completed"],
            "attempt history",
        )
        [final] = (run / "checkpoints/chain-000").glob("000000010000-*.npz")
        meta, arrays = _read(final)
        check(fingerprints(meta, arrays) == item["after"], f"final chain mismatch for {key}")
        fit = FitResult.load(run)
        for name in ("effects", "trace", "acceptance"):
            for path in [archive / key / item["old"], archive / key / item["new"]]:
                _, before = _read(path)
                np.testing.assert_array_equal(
                    before[name], getattr(fit, name)[0, : len(before[name])]
                )
            np.testing.assert_array_equal(arrays[name], getattr(fit, name)[0])
        rows.append(
            dict(
                run_id=key,
                policy=item["policy"],
                start=item["start"],
                resumed=item["boundary"],
                seconds=item["seconds"],
            )
        )
    check(len(rows) == 20, "expected 20 interrupted fits")
    write_json(out / "verified.json", rows)
    lines = [
        "# Recovery of 20 interrupted 3,000-subject fits",
        "",
        "For each fit an independent replay began one checkpoint earlier and continued through the last sweep without a restart. "
        "Array hashes, positions and both generator states matched at the recovery boundary and at the end. "
        "The retained trace, MH and effect arrays in both pre-interruption generations were also compared directly to the published arrays.",
        "",
        "This is a continuation check. It adds no independent data or posterior draws to the statistical comparison.",
        "",
        "| Run | Policy | Replay from | Resumed from | Replay seconds |",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        run = r["run_id"]
        lines.append(
            f"| [{run}](../../runs/{run}/report.md) | {r['policy']} | {r['start']} | {r['resumed']} | {r['seconds']:.1f} |"
        )
    lines.extend(
        [
            "",
            f"Total replay time across workers was {sum(r['seconds'] for r in rows):.2f} seconds.",
            "",
            "[Run IDs](inputs.json) · [Comparison](verified.json)",
            "",
        ]
    )
    write_text(out / "report.md", "\n".join(lines))
    print(out, len(rows), "exact matches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--compare",
        metavar="REPLAY_ID",
        help="Check existing replay fingerprints against completed fits",
    )
    args = parser.parse_args()
    home = storage_root()
    store = home / "comparisons"
    archive = store / read_studies()["sample_sizes"] / "interruption"
    evidence = read_json(archive / "manifest.json")
    keys = [
        run for run, old in evidence["previous"].items() if old["status"]["status"] == "interrupted"
    ]
    check(len(keys) == 20, "interrupted run count")
    keys.sort(key=lambda k: evidence["previous"][k]["status"]["iterations"][0])
    if args.compare:
        if Path(args.compare).name != args.compare or not args.compare.startswith("grid-recovery-"):
            parser.error("Expected a grid-recovery ID")
        compare(home, archive, store / args.compare, keys)
        return
    out = store / unique_id("grid-recovery")
    out.mkdir()
    print(out, flush=True)
    shutil.copyfile(__file__, out / Path(__file__).name)
    write_json(
        out / "inputs.json", dict(interruption=identity(evidence), runs=keys, jobs=args.jobs)
    )
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(replay, [(key, archive, out) for key in keys]))


if __name__ == "__main__":
    main()
