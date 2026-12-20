"""Scoring is downstream of fitting and only reads saved posterior summaries."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from cdp.diagnostics.plots import plot_diagnostics
from cdp.effects.estimators import summarize
from cdp.results import FitResult

from .storage import current_status, read_json, sha256, unique_id, write_json, write_text


def run_path(home, run_id):
    if not run_id.startswith("run-") or Path(run_id).name != run_id:
        raise ValueError("Invalid run ID")
    directory = home / "runs" / run_id
    if not directory.is_dir():
        raise ValueError(f"Run not found: {run_id}")
    return directory


def target_file(home, record):
    if record["scenario"] == "synthetic":
        return home / "datasets" / "synthetic" / "truth" / (record["dataset_id"] + ".json")
    return home / "datasets" / "population_targets.json"


def scoring_targets(home, manifest):
    record = manifest["dataset"]
    path = target_file(home, record)
    if "targets_sha256" in manifest and sha256(path) != manifest["targets_sha256"]:
        raise ValueError("Scoring target checksum mismatch")
    values = read_json(path)
    return values if record["scenario"] == "synthetic" else values[record["scenario"]]


def number(value):
    return "—" if value is None else f"{value:.5g}"


def report(home, directory, result=None):
    """Can be regenerated from compact output alone and separately stored targets."""
    manifest = read_json(directory / "manifest.json")
    result = FitResult.load(directory) if result is None else result
    cfg = result.config
    metrics = result.metrics
    truth = scoring_targets(home, manifest)
    scores = {
        key: summarize(result.samples[key], cfg.credible_level, target, matlab=cfg.matlab)
        for key, target in truth.items()
    }
    write_json(
        directory / "results" / "summary.json",
        dict(
            metrics=metrics,
            acceptance=result.acceptance_rates,
            warnings=result.warnings,
            info=result.info,
        ),
    )
    write_json(directory / "results" / "scoring.json", dict(targets=truth, estimates=scores))
    lines = [
        f"# {directory.name}",
        "",
        f"{manifest['scenario']} · {manifest['dataset']['dataset_id']} · {cfg.policy} policy",
        "",
        f"{cfg.n_chains} chains of {cfg.n_iterations} iterations, {cfg.burn_in} burn-in. "
        f"{len(cfg.effect_iterations)} predictive evaluations per chain.",
        "",
        f"Sampling took {result.info['runtime_seconds']:.2f} s on the last attempt. "
        f"Process peak RSS was {number(result.info['peak_memory_mib'])} MiB.",
        "",
        f"## Posterior summaries and {cfg.credible_level:.1%} equal-tailed intervals",
        "",
        "| Quantity | Mean | Median | SD | Lower | Upper | Bulk ESS | Tail ESS | R-hat | MCSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, m in metrics.items():
        values = [
            number(m[k])
            for k in ("mean", "median", "sd", "lower", "upper", "ess", "ess_tail", "rhat", "mcse")
        ]
        lines.append(f"| {key} | " + " | ".join(values) + " |")
    lines.extend(["", "## Simulation scores", ""])
    for name, score in scores.items():
        lines.append(
            f"- {name} target {truth[name]:.5g}, interval width {score['width']:.5g}, "
            f"covered {score['covered']}"
        )
    lines.extend(["", "## MH acceptance by chain", ""])
    for name, rates in result.acceptance_rates.items():
        lines.append(f"- {name} " + ", ".join(number(x) for x in rates))
    if result.warnings:
        lines.extend(
            ["", "## Diagnostics requiring attention", "", *["- " + w for w in result.warnings]]
        )
    if manifest["figures"]:
        from matplotlib import pyplot as plt

        fig = plot_diagnostics(result)
        try:
            fig.savefig(directory / "figures" / "diagnostics.png", dpi=120)
        finally:
            plt.close(fig)
        lines.extend(["", "![Chain traces and retained distributions](figures/diagnostics.png)"])
    lines.extend(
        ["", "A successful run alone does not establish convergence or reproduce the paper.", ""]
    )
    write_text(directory / "report.md", "\n".join(lines))
    return directory / "report.md"


def _stat(items, key, operation):
    values = [x[key] for x in items if x.get(key) is not None]
    return float(operation(values)) if values else None


def aggregate(rows):
    """Summarize across independent fits, using medians as prespecified point estimates."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["scenario"], row["n"], row["policy"])].append(row)
    output = []
    for (scenario, n, policy), items in sorted(groups.items()):
        completed = [r for r in items if r["status"] == "completed"]
        failed = sum(r["status"] == "failed" for r in items)
        group = dict(
            scenario=scenario,
            n=n,
            policy=policy,
            attempted=len(items),
            completed=len(completed),
            failed=failed,
            failure_rate=failed / len(items),
            interrupted=sum(r["status"] == "interrupted" for r in items),
            incomplete=len(items) - len(completed) - failed,
            runtime_seconds=_stat(items, "runtime_seconds", np.sum),
            peak_memory_mib=_stat(items, "peak_memory_mib", np.max),
            warnings=sum(bool(r.get("warnings")) for r in completed),
            effects={},
        )
        if completed:
            for key, target in completed[0]["scoring"]["targets"].items():
                if any(row["scoring"]["targets"].get(key) != target for row in completed):
                    raise ValueError("Cannot pool different population targets")
                estimates = [r["scoring"]["estimates"][key] for r in completed]
                diagnostics = [r["metrics"][key] for r in completed]
                point = np.array([r["median"] for r in estimates])
                error = point - target
                group["effects"][key] = dict(
                    target=target,
                    mean_estimate=float(point.mean()),
                    bias=float(error.mean()),
                    rmse=float(np.sqrt(np.mean(error**2))),
                    empirical_sd=float(np.std(point, ddof=1)) if len(point) > 1 else None,
                    coverage=_stat(estimates, "covered", np.mean),
                    interval_width=_stat(estimates, "width", np.mean),
                    ess_median=_stat(diagnostics, "ess", np.median),
                    ess_min=_stat(diagnostics, "ess", np.min),
                    rhat_max=_stat(diagnostics, "rhat", np.max),
                    mcse_mean=_stat(diagnostics, "mcse", np.mean),
                    n_flagged=sum(
                        m["rhat"] is None or m["rhat"] > 1.01 or m["ess"] is None or m["ess"] < 400
                        for m in diagnostics
                    ),
                )
        output.append(group)
    return output


def read_row(home, run_id):
    folder = run_path(home, run_id)
    record = read_json(folder / "manifest.json")
    status = current_status(folder)
    row = dict(
        run_id=run_id,
        scenario=record["scenario"],
        n=record["dataset"]["n"],
        replicate=record["dataset"]["replicate"],
        policy=record["policy"],
        status=status["status"],
        error=status.get("error"),
        runtime_seconds=status.get("runtime_seconds"),
        peak_memory_mib=status.get("peak_memory_mib"),
    )
    if status["status"] == "completed":
        summary = read_json(folder / "results" / "summary.json")
        row.update(
            metrics=summary["metrics"],
            warnings=summary["warnings"],
            scoring=read_json(folder / "results" / "scoring.json"),
        )
    return row


def batch_report(home, batch_id):
    directory = home / "comparisons" / batch_id
    manifest = read_json(directory / "manifest.json")
    rows = [read_row(home, key) for key in manifest["run_ids"]]
    groups = aggregate(rows)
    summary = dict(groups=groups, excluded=manifest["excluded"], runs=rows)
    if manifest.get("planning_error"):
        summary["planning_error"] = manifest["planning_error"]
    write_json(directory / "summary.json", summary)
    lines = [
        f"# {batch_id}",
        "",
        "Metrics use the posterior median of each completed fit. "
        "Incomplete fits and excluded inputs are counted separately.",
        "",
    ]
    if manifest.get("planning_error"):
        lines.extend(
            [
                "Planning failed. See [planning.log](planning.log).",
                "",
                manifest["planning_error"],
                "",
            ]
        )
    for group in groups:
        lines.extend(
            [
                f"## {group['scenario']} · n={group['n']} · {group['policy']}",
                "",
                f"{group['completed']}/{group['attempted']} completed, {group['failed']} failed, "
                f"{group['interrupted']} interrupted. {group['warnings']} completed fits with warnings.",
                f"Total run time {number(group['runtime_seconds'])} s. "
                f"Maximum process peak RSS {number(group['peak_memory_mib'])} MiB.",
                "",
                "| Effect | Target | Bias | RMSE | Empirical SD | Coverage | Width | Median ESS | Max R-hat | Mean MCSE | Flagged |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key, metric in group["effects"].items():
            cols = (
                "target",
                "bias",
                "rmse",
                "empirical_sd",
                "coverage",
                "interval_width",
                "ess_median",
                "rhat_max",
                "mcse_mean",
                "n_flagged",
            )
            lines.append("| " + key + " | " + " | ".join(number(metric[x]) for x in cols) + " |")
        lines.append("")
    lines.extend(
        [
            "Flags mark missing R-hat or bulk ESS, R-hat above 1.01 or bulk ESS below 400.",
            "",
            "## Excluded inputs",
            "",
        ]
    )
    lines.extend(f"- {r['dataset_id']} ({', '.join(r['errors'])})" for r in manifest["excluded"])
    lines.extend(["", "## Runs", ""])
    lines.extend(
        f"- [{r['run_id']}](../../runs/{r['run_id']}/report.md) ({r['status']})"
        + (f" {r['error']}" if r["error"] else "")
        for r in rows
    )
    write_text(directory / "report.md", "\n".join(lines) + "\n")
    return summary


def compare(home, run_ids):
    """Side-by-side only. Different datasets and policies are never silently pooled."""
    rows = [read_row(home, r) for r in run_ids]
    if any(row["status"] != "completed" for row in rows):
        raise ValueError("Comparison requires completed runs")
    directory = home / "comparisons" / unique_id("compare")
    write_json(directory / "comparison.json", rows)
    lines = [
        "# CDP run comparison",
        "",
        "Intervals describe each run separately.",
        "",
        "| Run | Scenario | Size | Replicate | Policy | Effect | Median | Lower | Upper | ESS | R-hat |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        for name in row["scoring"]["targets"]:
            metrics = row["metrics"][name]
            line = [
                row["run_id"],
                row["scenario"],
                str(row["n"]),
                str(row["replicate"]),
                row["policy"],
                name,
            ]
            lines.append(
                "| "
                + " | ".join(
                    line + [number(metrics[k]) for k in ("median", "lower", "upper", "ess", "rhat")]
                )
                + " |"
            )
    write_text(directory / "report.md", "\n".join(lines) + "\n")
    return directory / "report.md"
