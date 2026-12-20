"""Read-only integrity check on the reference catalog and saved CDP experiments."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml

from cdp.clustering.state import ClusterState
from cdp.experiments.comparison import aggregate, read_row, scoring_targets
from cdp.experiments.datasets import COMMIT, inspect_dataset, load_inputs, reference_tree
from cdp.experiments.storage import identity, read_json, sha256, storage_root, unique_id, write_json
from cdp.results import FitResult


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_catalog(home):
    original = home / "datasets" / "original"
    catalog = read_json(original / "manifest.json")
    directory, blobs = reference_tree(home, home / "references" / "matlab" / COMMIT)
    check(catalog["commit"] == COMMIT, "Unrecognized reference")
    invalid = []
    for name, digest in catalog["attributes_sha256"].items():
        check(sha256(original / name) == digest, f"Attribute checksum for {name}")
    for name in blobs:
        data = (home / "datasets" / "original" / Path(name).relative_to("datasets")).read_bytes()
        check(hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == blobs[name], name)
        check(data == (directory / name).read_bytes(), f"Modified MATLAB original {name}")
    for name, record in catalog["datasets"].items():
        path = home / "datasets" / record["original"]
        check(sha256(path) == record["sha256"], f"Original checksum for {name}")
        status, raw = inspect_dataset(
            path,
            record["n"],
            len(record["binary_covariates"]),
            len(record["continuous_covariates"]),
            record["outcome_type"] == "binary",
        )
        check(
            all(record[key] == val for key, val in status.items()), f"Validation record for {name}"
        )
        if not record["valid"]:
            check(raw is None and "input" not in record, f"Unexpected input for {name}")
            invalid.append(name)
            continue
        inputs = load_inputs(home / "datasets", record)
        check(set(inputs) == set(raw) == {"X", "treatment", "outcome"}, name)
        for key in raw:
            np.testing.assert_array_equal(raw[key], inputs[key])
    check(len(catalog["datasets"]) == 70 and invalid == ["scen3_n1000_run_ID4"], "Dataset count")
    return dict(commit=COMMIT, blobs=len(blobs), valid=69, excluded=invalid)


def verify_source(home, info, verified):
    archive = home / info["archive"]
    pair = (info["archive_sha256"], info["package_sha256"])
    if pair in verified:
        return
    check(sha256(archive) == pair[0], f"Source archive checksum for {archive}")
    with ZipFile(archive) as f:
        check(f.testzip() is None, f"Source CRC for {archive}")
        digest = identity(
            {
                name.removeprefix("src/cdp/"): hashlib.sha256(f.read(name)).hexdigest()
                for name in f.namelist()
                if name.startswith("src/cdp/") and name.endswith(".py")
            }
        )
    check(digest == pair[1], f"Package fingerprint for {archive}")
    verified.add(pair)


def verify_run(home, folder, verified):
    status = read_json(folder / "status.json")
    manifest = read_json(folder / "manifest.json")
    check(
        manifest["run_id"] == folder.name and identity(manifest) == status["manifest_sha256"],
        "manifest",
    )
    env = read_json(folder / "environment.json")
    settings = yaml.safe_load((folder / "config.yaml").read_text())
    check(identity(env) == manifest["environment_sha256"], "environment")
    check(identity(settings) == manifest["config_sha256"], "config")
    verify_source(home, manifest["source"], verified)
    check(
        set(load_inputs(home / "datasets", manifest["dataset"])) == {"X", "treatment", "outcome"},
        "inputs",
    )
    if status["status"] != "completed":
        return status["status"]
    result = FitResult.load(folder)
    cfg = result.config
    check(result.info["run_id"] == folder.name, "fit ID")
    # Compare persisted representations directly. Loading an older fit fills in
    # subsequent optional settings (e.g. backend) with backward-compatible defaults.
    with np.load(folder / "posterior" / "posterior.npz", allow_pickle=False) as archive:
        raw_config = json.loads(str(archive["metadata"]))["config"]
    check(identity(raw_config) == identity(settings["model"]), "fit config")
    check(status["iterations"] == [cfg.n_iterations] * cfg.n_chains, "chain completion")
    check((folder / "report.md").stat().st_size > 0, "report missing")
    if manifest["figures"]:
        check((folder / "figures" / "diagnostics.png").stat().st_size > 0, "figure missing")
    meta_x = result.info["preprocessing"]
    col = np.argsort(meta_x["order"])[result.missing_indices[:, 1]]
    center, scale = (np.asarray(meta_x[k])[col] for k in ("center", "scale"))
    check(read_json(folder / "results/input.json")["preprocessing"] == meta_x, "preprocessing")
    for i in range(cfg.n_chains):
        files = sorted((folder / "checkpoints" / f"chain-{i:03d}").glob("*.npz"))
        check(len(files) == 2, "checkpoint generation count")
        for file in files:
            check(sha256(file) == file.stem.split("-")[-1], f"checkpoint checksum {file}")
            with np.load(file, allow_pickle=False) as cp:
                meta = json.loads(str(cp["metadata"]))
                signature = meta["signature"]
                check(signature["config"] == identity(raw_config), "checkpoint config")
                check(
                    signature["chain"] == i and signature["run"] == status["manifest_sha256"],
                    "checkpoint ID",
                )
                check(
                    signature["data"] == result.info["preprocessing"]["checksum"], "checkpoint data"
                )
                k, p = meta["iteration"], meta["position"]
                check(p == sum(it <= k for it in cfg.effect_iterations), "effect position")
                np.testing.assert_array_equal(cp["effects"], result.effects[i, :p])
                np.testing.assert_array_equal(cp["trace"], result.trace[i, :k])
                np.testing.assert_array_equal(cp["acceptance"], result.acceptance[i, :k])
                state = ClusterState(*(cp[key] for key in ClusterState._fields))
                state.validate()
                if k:
                    np.testing.assert_array_equal(
                        result.trace[i, k - 1, 1:], np.r_[state.sizes, state.alpha]
                    )
                if k == cfg.n_iterations:
                    means = cp["imputed_sum"] / (cfg.n_iterations - cfg.burn_in)
                    np.testing.assert_array_equal(center + scale * means, result.imputation_mean[i])
                    np.testing.assert_array_equal(
                        center + scale * cp["imputed"], result.imputation_last[i]
                    )
        check(k == cfg.n_iterations, "final checkpoint missing")
    score = read_json(folder / "results" / "scoring.json")
    check(score["targets"] == scoring_targets(home, manifest), "scoring targets")
    summary = read_json(folder / "results" / "summary.json")
    check(summary["acceptance"] == result.acceptance_rates, "acceptance rates")
    # Use order statistics and explicit interpolation to cross-check the package's quantiles.
    tail = (1 - cfg.credible_level) / 2
    for name, samples in result.samples.items():
        recorded = summary["metrics"][name]
        ranks = np.arange(samples.size)
        probabilities = np.array([tail, 1 - tail])
        positions = (
            probabilities * samples.size - 0.5 if cfg.matlab else probabilities * (samples.size - 1)
        )
        lo, hi = np.interp(positions, ranks, np.sort(samples.ravel()))
        np.testing.assert_allclose(
            [samples.mean(), np.median(samples), lo, hi, hi - lo],
            [recorded[key] for key in ("mean", "median", "lower", "upper", "width")],
            rtol=1e-12,
            atol=1e-12,
        )
        if samples.size > 1:
            np.testing.assert_allclose(
                np.std(samples, ddof=1), recorded["sd"], rtol=1e-12, atol=1e-12
            )
        if name in score["targets"]:
            target = score["targets"][name]
            covered = lo < target < hi if cfg.matlab else lo <= target <= hi
            check(covered == score["estimates"][name]["covered"], "coverage")
            check(
                all(
                    recorded[k] == v for k, v in score["estimates"][name].items() if k != "covered"
                ),
                "scoring vs summary",
            )
    return status["status"]


def verify_batches(home):
    """Check batch membership and rebuild each published summary from individual runs."""
    members = set()
    published, pending, excluded = [], [], []
    for path in sorted((home / "comparisons").glob("batch-*/manifest.json")):
        folder = path.parent
        batch = read_json(path)
        key = folder.name
        keys = batch["run_ids"]
        check(batch["batch_id"] == key, f"Wrong batch ID for {key}")
        check(
            len(keys) == len(set(keys)) and not members.intersection(keys),
            f"Duplicate run in {key}",
        )
        members.update(keys)
        for run_id in keys:
            info = read_json(home / "runs" / run_id / "manifest.json")
            check(info["batch_id"] == key, f"Mismatched owner for {run_id}")
        if not (folder / "summary.json").is_file():
            pending.append(key)
            continue
        summary = read_json(folder / "summary.json")
        check(batch["excluded"] == summary["excluded"], f"Changed exclusions in {key}")
        for record in batch["excluded"]:
            check(not record["valid"], f"Valid input excluded from {key}")
            excluded.append(dict(batch=key, dataset=record["dataset_id"]))
        rows = [read_row(home, run_id) for run_id in keys]
        # Early successful rows did not carry the optional error field.
        recorded = [{"error": None, **row} for row in summary["runs"]]
        check(rows == recorded, f"Batch and individual reports disagree in {key}")
        check(aggregate(rows) == summary["groups"], f"Changed aggregate metrics in {key}")
        check((folder / "report.md").stat().st_size > 0, f"No batch report for {key}")
        published.append(key)
    actual = {p.name for p in (home / "runs").glob("run-*") if p.is_dir()}
    check(actual == members, f"Unmatched batch membership for {sorted(actual ^ members)}")
    return dict(
        published=len(published), pending=pending, run_count=len(members), excluded=excluded
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--save", action="store_true", help="Write a fresh verification ledger under comparisons"
    )
    args = cli.parse_args()
    home = storage_root()
    results = dict(catalog=verify_catalog(home), runs={}, errors={})
    verified = set()
    for folder in sorted((home / "runs").glob("run-*")):
        try:
            results["runs"][folder.name] = verify_run(home, folder, verified)
        except Exception as error:
            results["errors"][folder.name] = f"{type(error).__name__}: {error}"
    results["archives"] = len(verified)
    results["statuses"] = dict(Counter(results["runs"].values()))
    try:
        results["batches"] = verify_batches(home)
    except Exception as error:
        results["errors"]["batches"] = f"{type(error).__name__}: {error}"
    print(json.dumps({k: v for k, v in results.items() if k != "runs"}, indent=2))
    if args.save:
        path = home / "comparisons" / unique_id("integrity") / "verification.json"
        write_json(path, results)
        print(path)
    if results["errors"]:
        raise SystemExit("Some checks failed. No existing runs were modified.")


if __name__ == "__main__":
    main()
