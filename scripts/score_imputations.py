"""Evaluate saved posterior imputation means on artificial deletions. No fitting."""

import hashlib

import numpy as np
import pandas as pd
from study_ledger import read_studies

from cdp.experiments.storage import (
    read_json,
    sha256,
    storage_root,
    unique_id,
    write_json,
    write_text,
)
from cdp.results import FitResult


def regenerate(inputs, scenario, seed):
    x = inputs["X"]
    t = inputs["treatment"]
    y = inputs["outcome"]
    if scenario == "scenario1_mar":
        b1, b2, z, _ = x.T
        z = (z - z.mean()) / z.std(ddof=1)
        logits = np.stack((b2 + y - 2, z + t - 2, y - t - 1.5, -b1 - b2 - 0.9), axis=1)
    elif scenario == "synthetic_mar":
        logits = (0.8 * t + 0.6 * y - 2)[:, None]
    else:
        raise ValueError("Only artificial MAR validation studies have hidden values for scoring")
    u = np.random.default_rng(seed).uniform(size=x.shape)
    return u < (1 / (1 + np.exp(-logits)))


def evaluate(folder, home):
    record = read_json(folder / "manifest.json")
    info = read_json(folder / "results/input.json")
    mask_info = info["missingness"]
    stats = info["preprocessing"]
    result = FitResult.load(folder)
    data = record["dataset"]
    assert mask_info["kind"] == "simulated" and not mask_info["complete_initialization"]
    assert result.config.n_chains == 4 and result.config.n_iterations == 6000
    assert not result.config.matlab and result.info["preprocessing"] == stats
    path = home / "datasets" / data["input"]
    assert sha256(path) == data["input_sha256"]
    with np.load(path, allow_pickle=False) as source:
        mask = regenerate(source, record["scenario"], record["mask_seed"])
        x = source["X"]
    assert mask_info["mask_sha256"] == hashlib.sha256(mask.tobytes()).hexdigest()
    assert mask.sum() == mask_info["count"] == stats["n_missing"]
    assert stats["order"] == list(range(x.shape[1]))
    np.testing.assert_array_equal(np.argwhere(mask), result.missing_indices)
    row, col = result.missing_indices.T
    # Reconstruct all four reported means from the checkpoint accumulators, in input units.
    for chain_id, means in enumerate(result.imputation_mean):
        checkpoint = sorted((folder / "checkpoints" / f"chain-{chain_id:03d}").glob("*.npz"))[-1]
        assert sha256(checkpoint) == checkpoint.stem.split("-")[-1]
        with np.load(checkpoint, allow_pickle=False) as archive:
            saved = archive["imputed_sum"] / (result.config.n_iterations - result.config.burn_in)
        restored = np.array(stats["center"])[col] + np.array(stats["scale"])[col] * saved
        np.testing.assert_allclose(means, restored, atol=1e-12, rtol=0)
    for j in range(x.shape[1]):
        binary = j in data["binary_covariates"]
        observed = x[~mask[:, j], j]
        if not binary:
            np.testing.assert_allclose(
                [stats["center"][j], stats["scale"][j]],
                [observed.mean(), observed.std(ddof=1)],
                rtol=0,
                atol=1e-12,
            )
        keep = col == j
        if binary:
            assert np.all(
                (result.imputation_mean[:, keep] >= 0) & (result.imputation_mean[:, keep] <= 1)
            )
        predictions = result.imputation_mean[:, keep].mean(axis=0)
        hidden = x[row[keep], j]
        errors = predictions - hidden
        baseline = observed.mean() - hidden
        yield dict(
            run_id=folder.name,
            scenario=record["scenario"],
            replicate=data["replicate"],
            column=j,
            metric="Brier" if binary else "RMSE",
            total=len(x),
            masked=len(hidden),
            error=errors.sum(),
            squared=errors @ errors,
            reference=baseline @ baseline,
        )


def summarize(rows):
    results = []
    for (scenario, j, metric), group in rows.groupby(["scenario", "column", "metric"]):
        count = int(group.masked.sum())
        power = 1 if metric == "Brier" else 0.5
        results.append(
            dict(
                scenario=scenario,
                column=int(j),
                metric=metric,
                fits=len(group),
                masked=count,
                total=int(group.total.sum()),
                bias=float(group.error.sum() / count),
                loss=float((group.squared.sum() / count) ** power),
                observed_mean_loss=float((group.reference.sum() / count) ** power),
            )
        )
    return results


def main():
    home = storage_root()
    ledger = read_studies()
    scored = []
    for name in ("extended", "panel"):
        index = read_json(home / "comparisons" / ledger[name] / "index.json")
        for workflow in ("scenario1_mar", "synthetic_mar"):
            batch = read_json(home / "comparisons" / index[workflow] / "summary.json")
            assert not batch["excluded"]
            for row in batch["runs"]:
                assert row["status"] == "completed" and row["scenario"] == workflow
                scored.extend(evaluate(home / "runs" / row["run_id"], home))
    frame = pd.DataFrame(scored)
    for workflow, count in [("scenario1_mar", 10), ("synthetic_mar", 25)]:
        cohort = frame[frame.scenario == workflow]
        assert cohort.run_id.nunique() == count
        assert set(cohort.replicate) == set(range(1, count + 1))
    groups = summarize(frame)
    output = home / "comparisons" / unique_id("imputation")
    write_json(output / "summary.json", groups)
    frame.to_csv(output / "fits.csv", index=False)
    lines = [
        "# Imputation checks on simulated deletions",
        "",
        "The four chain means for each deleted coordinate were averaged in input units. "
        "Bias is prediction minus hidden value. Loss pools masked entries within each "
        "covariate. The reference predicts each column’s observed mean in that dataset. "
        "Lower Brier score or RMSE indicates smaller squared errors. Columns are zero-based.",
        "",
        "| Workflow | X column | Fits | Masked / total | Metric | Bias | CDP loss | Observed mean loss |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in groups:
        lines.append(
            "| {scenario} | {column} | {fits} | {masked}/{total} | {metric} | "
            "{bias:.5f} | {loss:.5f} | {observed_mean_loss:.5f} |".format(**r)
        )
    lines.extend(
        [
            "",
            "All mask indices, hashes and counts, observed-only scales, binary probability bounds "
            "and posterior means reconstructed from final checkpoint accumulators passed. "
            "Only artificial deletions have available reference values. These observational comparisons "
            "do not prove missingness assumptions or quantify calibration for genuine missing values.",
            "",
            "[Per-run error totals](fits.csv) · [Numerical scores](summary.json)",
            "",
        ]
    )
    write_text(output / "report.md", "\n".join(lines))
    print(output)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
