"""Rebuild the matched Python-policy reports for the launcher sizes or the full CDP grid."""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from study_ledger import read_studies
from validation_report import COLORS, INK, MARK, TITLES, effect_label, style

from cdp.config import ModelConfig
from cdp.experiments.comparison import aggregate, number
from cdp.experiments.configuration import load_config
from cdp.experiments.storage import read_json, storage_root, unique_id, write_json, write_text
from cdp.results import FitResult

SIZES = {"scenario1": 100, "scenario1_mar": 100, "scenario3": 1000}
POLICIES = ("validated", "matlab")
ROOT = Path(__file__).resolve().parents[1]


def read_runs(home, batches, original, *, additional=False):
    rows = []
    repeated = []
    excluded = []
    matched = {}
    for label, batch in batches.items():
        directory = home / "comparisons" / batch
        ledger = read_json(directory / "summary.json")
        scenario, policy = label.rsplit("_", 1)
        assert policy in POLICIES
        config = load_config(ROOT / f"configs/experiments/paper_{scenario}.yaml")
        sizes = set(config.sizes) - {SIZES[scenario]} if additional else {SIZES[scenario]}
        expected = {(n, i) for n in sizes for i in range(1, 11)}
        if scenario == "scenario3" and 1000 in sizes:
            expected.remove((1000, 4))
            assert [item["dataset_id"] for item in ledger["excluded"]] == ["scen3_n1000_run_ID4"]
            excluded.append(dict(policy=policy, **ledger["excluded"][0]))
        else:
            assert not ledger["excluded"]
        assert sorted((r["n"], r["replicate"]) for r in ledger["runs"]) == sorted(expected)
        for row in ledger["runs"]:
            rep, n = row["replicate"], row["n"]
            assert row["scenario"] == scenario and row["policy"] == policy
            folder = home / "runs" / row["run_id"]
            manifest = read_json(folder / "manifest.json")
            assert manifest["batch_id"] == batch
            settings = yaml.safe_load((folder / "config.yaml").read_text())
            model = settings["model"]
            prescribed = config.settings(n, rep)
            target_config = replace(
                ModelConfig(**prescribed["model"]), backend="numba", policy=policy
            )
            assert ModelConfig(**model) == target_config
            assert manifest["mask_seed"] == prescribed["mask_seed"]
            assert manifest["model_seed"] == target_config.random_state
            assert manifest["dataset"]["dataset_id"] == f"{config.reference}_n{n}_run_ID{rep}"
            assert model["policy"] == policy
            assert model["n_iterations"] == 10000 and model["burn_in"] == 2000
            assert model["effect_start"] == 2000 and model["effect_interval"] == 100
            assert model["n_chains"] == 1 and model["n_auxiliary"] == 5
            assert model["n_prior_draws"] == 10000 and model["n_predictive"] == 1000
            mask = (
                read_json(folder / "results/input.json")["missingness"]
                if (folder / "results/input.json").exists()
                else {}
            )
            if scenario.endswith("_mar") and mask:
                assert mask["complete_initialization"] == (policy == "matlab")
                assert mask["seed"] == manifest["mask_seed"]
            row.update(
                batch_id=batch,
                dataset=manifest["dataset"]["dataset_id"],
                dataset_sha256=manifest["dataset"]["sha256"],
                mask_sha256=mask.get("mask_sha256"),
                n_deleted=mask.get("count", 0),
                model_seed=str(manifest["model_seed"]),
                mask_seed=str(manifest["mask_seed"] or ""),
            )
            rows.append(row)
            pair = matched.setdefault((scenario, n, rep), {})
            assert policy not in pair
            pair[policy] = (row, {k: v for k, v in model.items() if k != "policy"})
            if (
                n == (250 if scenario == "scenario3" else 100)
                and rep == 1
                and row["status"] == "completed"
            ):
                old = read_json(home / "comparisons" / original[label] / "summary.json")["runs"][0][
                    "run_id"
                ]
                x = FitResult.load(home / "runs" / old)
                z = FitResult.load(folder)
                fields = (
                    "effects",
                    "trace",
                    "acceptance",
                    "imputation_mean",
                    "imputation_last",
                    "missing_indices",
                )
                for field in fields:
                    np.testing.assert_array_equal(getattr(x, field), getattr(z, field))
                repeated.append(dict(run_id=row["run_id"], original=old, arrays=fields))
    contrasts = []
    for (scenario, n, rep), pair in sorted(matched.items()):
        a, b = (pair[method] for method in POLICIES)
        assert a[1] == b[1]
        first, second = a[0], b[0]
        for key in ("dataset_sha256", "dataset", "model_seed", "mask_seed"):
            assert first[key] == second[key]
        if first["status"] != "completed" or second["status"] != "completed":
            continue
        assert (
            first["mask_sha256"] == second["mask_sha256"]
            and first["n_deleted"] == second["n_deleted"]
        )
        for key, target in first["scoring"]["targets"].items():
            assert second["scoring"]["targets"][key] == target
            record = dict(
                scenario=scenario,
                replicate=rep,
                quantity=key,
                target=target,
                n=n,
                dataset=first["dataset"],
                dataset_sha256=first["dataset_sha256"],
                model_seed=first["model_seed"],
                mask_seed=first["mask_seed"],
                mask_sha256=first["mask_sha256"],
                n_deleted=first["n_deleted"],
            )
            for row in (first, second):
                method = row["policy"]
                record[method + "_id"] = row["run_id"]
                assert row["metrics"][key]["rhat"] is None
                for item in ("median", "lower", "upper", "ess", "mcse"):
                    record[method + "_" + item] = row["metrics"][key][item]
                record[method + "_covered"] = row["scoring"]["estimates"][key]["covered"]
            delta = record["validated_median"] - record["matlab_median"]
            contrasts.append(dict(**record, difference=delta, absolute_difference=abs(delta)))
    return rows, pd.DataFrame(contrasts), repeated, excluded


def draw(frame, folder):
    fig = plt.figure(figsize=(12.5, 10.7))
    grid = fig.add_gridspec(3, 2)
    for i, ((name, quantity), subset) in enumerate(
        frame.groupby(["scenario", "quantity"], sort=True)
    ):
        ax = fig.add_subplot(grid[i // 2, i % 2] if i < 4 else grid[2, :])
        target = subset.target.unique().item()
        ax.axhline(target, ls="--", lw=1.3, color=INK)
        for sign, policy, color in zip((-1, 1), POLICIES, COLORS, strict=True):
            x = subset.replicate + 0.12 * sign
            ax.vlines(
                x,
                subset[policy + "_lower"],
                subset[policy + "_upper"],
                lw=1.4,
                color=color,
                alpha=0.69,
            )
            ax.scatter(
                x,
                subset[policy + "_median"],
                color=color,
                s=36,
                zorder=3,
                edgecolor="white",
                lw=0.7,
            )
        if name == "scenario3":
            ax.axvspan(3.6, 4.4, color="#E5EBEE", alpha=0.8, zorder=0)
            ax.text(
                4,
                0.045,
                "Excluded",
                ha="center",
                transform=ax.get_xaxis_transform(),
                color=INK,
                fontsize=9,
            )
        ax.set_xticks(range(1, 11))
        ax.set_xlim(0.4, 10.6)
        ax.set_title(
            f"{TITLES[name]}   ·   {effect_label(name, quantity)}   ·   n = {SIZES[name]:,}",
            loc="left",
            weight="bold",
            color=INK,
            fontsize=11.5,
            pad=9,
        )
        ax.set_ylabel(f"Target {target:.4g}", color=INK)
        if i == 4:
            ax.set_xlabel("Replicate ID", color=INK)
        style(ax)
    fig.suptitle(
        "Matched policy comparison at the original sample sizes",
        fontsize=17,
        color=INK,
        weight="bold",
        y=0.984,
    )
    handles = [Line2D([], [], marker="o", color=color, lw=1) for color in COLORS] + [
        Line2D([], [], ls="--", color=INK)
    ]
    fig.legend(
        handles,
        ["Validated Python", "MATLAB policy in Python", "Population target"],
        ncols=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
    )
    fig.text(
        0.5,
        0.012,
        "Posterior medians and 95% intervals from 81 predictive evaluations per fit. Single chains cannot estimate between-chain R-hat.",
        ha="center",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout(rect=(0.01, 0.039, 0.99, 0.9), w_pad=2.2, h_pad=2.2)
    fig.savefig(folder / "estimates.png", dpi=140)
    plt.close(fig)


def draw_sizes(frame, folder):
    """Display all completed pairs in the full study without averaging across sizes."""
    fig, axes = plt.subplots(5, 2, figsize=(12, 14.2))
    grouped = frame.groupby(["scenario", "quantity"], sort=True)
    for ((name, quantity), subset), (left, right) in zip(grouped, axes, strict=True):
        target = subset.target.unique().item()
        left.axhline(target, ls="--", lw=1.2, color=INK)
        right.axhline(0, ls="--", lw=1.2, color=INK)
        sizes = sorted(subset.n.unique())
        for i, n in enumerate(sizes):
            pairs = subset[subset.n == n].sort_values("replicate")
            spread = (pairs.replicate - 5.5) * 0.024
            for sign, method, color in zip((-1, 1), POLICIES, COLORS, strict=True):
                values = pairs[f"{method}_median"]
                center = i + 0.163 * sign
                left.scatter(center + spread, values, s=19, c=color, alpha=0.7, zorder=3, lw=0)
                left.plot(
                    [center - 0.13, center + 0.13], [values.mean()] * 2, lw=3, c=color, zorder=4
                )
            right.scatter(
                i + spread * 2, pairs.difference, s=21, c=MARK, alpha=0.68, lw=0, zorder=3
            )
            right.plot([i - 0.23, i + 0.23], [pairs.difference.mean()] * 2, lw=3, c=MARK, zorder=4)
        left.set_title(
            f"{TITLES[name]}   ·   {effect_label(name, quantity)}",
            loc="left",
            weight="bold",
            fontsize=11,
            color=INK,
        )
        right.set_title("Validated minus source policy", loc="left", fontsize=11, color=INK)
        for ax in (left, right):
            ax.set_xticks(np.arange(len(sizes)), [f"n = {n:,}" for n in sizes])
            ax.set_xlim(-0.54, len(sizes) - 0.46)
            style(ax)
    fig.suptitle(
        "Posterior medians by sample size and policy",
        fontsize=17,
        weight="bold",
        color=INK,
        y=0.986,
    )
    handles = [Line2D([], [], marker="o", ls="", color=c) for c in (*COLORS, MARK)] + [
        Line2D([], [], ls="--", color=INK)
    ]
    fig.legend(
        handles,
        ["Validated Python", "MATLAB policy in Python", "Within-dataset change", "Target or zero"],
        ncols=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.957),
    )
    fig.text(
        0.5,
        0.013,
        "Each dot is one replicate. Bars show means. Scenario 3 at n = 1,000 excludes the truncated fourth file.",
        ha="center",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout(rect=(0.01, 0.032, 0.99, 0.935), h_pad=1.6, w_pad=2.4)
    fig.savefig(folder / "estimates.png", dpi=145)
    plt.close(fig)


def build(home, folder, plans, previous, extras=None):
    rows, pairs, repeated, excluded = read_runs(home, plans, previous)
    if extras is not None:
        more, additional, repeats, rejected = read_runs(home, extras, previous, additional=True)
        assert not rejected
        rows += more
        assert len(rows) == len({r["run_id"] for r in rows}) == 218
        assert len({(r["scenario"], r["n"], r["replicate"], r["policy"]) for r in rows}) == 218
        pairs = pd.concat([pairs, additional], ignore_index=True).sort_values(
            ["scenario", "n", "replicate", "quantity"]
        )
        repeated.extend(repeats)
        plans = {**plans, **{f"{key}_additional": value for key, value in extras.items()}}
    groups = aggregate(rows)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "evidence.json", dict(batches=plans, repeated=repeated, excluded=excluded))
    write_json(folder / "groups.json", groups)
    pairs.to_csv(folder / "pairs.csv", index=False)
    completed = sum(r["status"] == "completed" for r in rows)
    lines = [
        "# Matched CDP policy comparisons",
        "",
        f"Completed {completed} of {len(rows)} eligible fits. The same malformed dataset was "
        f"excluded {len(excluded)} times across policies. All attempts and run IDs are in the batch reports. "
        "Both methods run in Python. These comparisons quantify sensitivity to an entire policy, "
        "including differences in random-number consumption. Direct MATLAB parity is unverified.",
        "",
        "The two policies share data checksums, model and mask seeds, and all model settings except "
        "policy. The masks themselves agree. Only the MATLAB comparison of artificial deletions "
        "initializes from hidden observations. Both policies use 10,000 sweeps, 2,000 burn-in, "
        "five auxiliaries, 10,000 prior draws and 1,000 predictive observations. Evaluations include "
        "iteration 2,000. The 81 effect draws per fit cannot pass a bulk ESS threshold of 400 and "
        "one chain gives no between-chain R-hat. Treat the results as descriptive.",
        "",
        f"Rechecks of ID 1 with identical settings to the pilot reproduced all six arrays "
        f"in {len(repeated)} fits. "
        + (
            "The earlier study used n=250 for Scenario 3, and this one uses n=1,000."
            if extras is None
            else "The table includes each workflow, size, ID and policy once. "
            "The trial at n=1,000 in Scenario 3 has nine valid replicate IDs. "
            "Assess the four-chain study separately for convergence."
        ),
        "",
    ]
    if completed == len(rows) and len(plans) == 6:
        draw(pairs, folder)
        lines.extend(["![Matched posterior estimates](estimates.png)", ""])
    elif completed == len(rows) and extras is not None:
        draw_sizes(pairs, folder)
        lines.extend(["![Estimates and within-data changes by size](estimates.png)", ""])
    lines += [
        "## Aggregate results",
        "",
        "Estimates average the per-fit posterior median. SD is the empirical sample standard deviation "
        "over replicates. Coverage is the fraction of 95% intervals containing the population target. "
        "MCSE refers to the posterior mean. The time column sums the run durations once per group.",
        "",
        "| Workflow | n | Policy | Fit count | Failed | Incomplete | Warnings | Seconds | Peak MiB |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        lines.append(
            f"| {TITLES[g['scenario']]} | {g['n']} | {g['policy']} | {g['completed']}/{g['attempted']} | {g['failed']} | {g['incomplete']} | {g['warnings']} | {g['runtime_seconds']:.1f} | {number(g['peak_memory_mib'])} |"
        )
    lines += [
        "",
        "| Workflow | n | Policy | Effect | Target | Estimate | Bias | RMSE | SD | Coverage | Width | Median ESS | Mean MCSE |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        for name, m in g["effects"].items():
            values = [
                number(m[k])
                for k in (
                    "target",
                    "mean_estimate",
                    "bias",
                    "rmse",
                    "empirical_sd",
                    "coverage",
                    "interval_width",
                    "ess_median",
                    "mcse_mean",
                )
            ]
            lines.append(
                f"| {TITLES[g['scenario']]} | {g['n']} | {g['policy']} | {effect_label(g['scenario'], name)} | "
                + " | ".join(values)
                + " |"
            )
    lines += [
        "",
        "## Within-dataset changes",
        "",
        "Differences are validated minus source-policy medians. Only completed pairs enter these summaries.",
        "",
        "| Workflow | n | Effect | Pairs | Mean change | Mean absolute change | Minimum | Maximum |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    if not pairs.empty:
        for (task, size, quantity), data in pairs.groupby(["scenario", "n", "quantity"]):
            d = data.difference
            lines.append(
                f"| {TITLES[task]} | {size} | {effect_label(task, quantity)} | {len(d)} | {d.mean():+.5g} | {d.abs().mean():.5g} | {d.min():+.5g} | {d.max():+.5g} |"
            )
    lines += [
        "",
        "[Paired estimates](pairs.csv) · [Metrics](groups.json) · [Checks and exclusions](evidence.json)",
        "",
        "## Batches",
        "",
    ]
    lines.extend(f"- [{label}](../{batch}/report.md)" for label, batch in plans.items())
    write_text(folder / "report.md", "\n".join(lines) + "\n")
    print(folder, "completed", completed, "of", len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-sizes", action="store_true", help="Add all remaining sample sizes")
    args = parser.parse_args()
    home = storage_root()
    ledger = read_studies()
    store = home / "comparisons"
    plans, previous = (
        read_json(store / ledger[key] / "index.json") for key in ("launchers", "paired")
    )
    assert set(plans) == {f"{name}_{policy}" for name in SIZES for policy in POLICIES}
    extras = read_json(store / ledger["sample_sizes"] / "index.json") if args.all_sizes else None
    name = "full-grid" if args.all_sizes else "policy-comparison"
    build(home, store / unique_id(name), plans, previous, extras)


if __name__ == "__main__":
    main()
