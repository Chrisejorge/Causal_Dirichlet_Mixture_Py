"""Rebuild the cross-study scientific report from stored ledgers, without refitting."""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from study_ledger import ledger_path, read_studies

from cdp.experiments.comparison import aggregate, number
from cdp.experiments.configuration import BENCHMARKS
from cdp.experiments.storage import read_json, storage_root, unique_id, write_json, write_text
from cdp.results import FitResult

STUDIES = {
    "registered": "Registered 1,000-sweep fits",
    "extended": "Mixing follow-up on the same inputs",
    "single_start": "One initial path on Scenario 3",
    "paired_initial": "Earlier source comparison before the singleton fix",
    "paired": "Matched 10,000-sweep comparison",
    "panel": "Additional replicates with the extended settings",
    "conditional": "Optional conditional proposal on selected extended inputs",
    "thesis": "Four-covariate Sim-7 reconstruction",
    "pooled": "Combined extended cohorts, counting each dataset once",
}
TITLES = dict(
    zip(
        BENCHMARKS,
        (
            "Scenario 1",
            "Scenario 1 MAR",
            "Scenario 3",
            "Synthetic binary",
            "Synthetic MAR",
            "Synthetic continuous",
        ),
        strict=True,
    )
)
TITLES["thesis_sim7"] = "Synthetic Sim-7"
INK = "#153545"
COLORS = ("#196D80", "#6944AB")
MARK = "#B74719"


def read_ledger(home, sources, stages):
    studies = {}
    ids = set()
    evidence = {}
    for stage in stages:
        link = sources[stage]
        batches = (
            link
            if isinstance(link, dict)
            else read_json(home / "comparisons" / link / "index.json")
        )
        evidence[stage] = batches
        rows = []
        for key in batches.values():
            folder = home / "comparisons" / key
            manifest = read_json(folder / "manifest.json")
            result = read_json(folder / "summary.json")
            if result["excluded"] or manifest["run_ids"] != [r["run_id"] for r in result["runs"]]:
                raise ValueError(f"Inspect exclusions or incomplete manifest in {key}")
            for row in result["runs"]:
                rid = row["run_id"]
                if rid in ids:
                    raise ValueError(f"Duplicate run {rid}")
                ids.add(rid)
                info = read_json(home / "runs" / rid / "manifest.json")
                if info["batch_id"] != key:
                    raise ValueError(f"Run {rid} belongs to another batch")
                rows.append(
                    {
                        **row,
                        "batch_id": key,
                        "dataset": info["dataset"]["dataset_id"],
                        "model_seed": info["model_seed"],
                        "mask_seed": info["mask_seed"],
                        "input_sha256": info["dataset"]["input_sha256"],
                    }
                )
        studies[stage] = rows
    if "panel" in studies and "extended" in studies:
        combined = studies["extended"] + studies["panel"]
        for task in BENCHMARKS:
            actual = sorted(r["replicate"] for r in combined if r["scenario"] == task)
            expected = list(range(1, 26 if task.startswith("synthetic") else 11))
            if actual != expected:
                raise ValueError(f"Incorrect or duplicate panel IDs for {task}")
        studies["pooled"] = combined
    for pair in (("registered", "extended"), ("paired_initial", "paired")):
        if set(pair) <= set(studies):

            def matched(records):
                return {
                    (r["scenario"], r["replicate"], r["policy"]): (
                        r["model_seed"],
                        r["mask_seed"],
                        r["input_sha256"],
                    )
                    for r in records
                }

            if matched(studies[pair[0]]) != matched(studies[pair[1]]):
                raise ValueError(f"Unmatched inputs or seeds in {pair}")
    return studies, evidence


def flagged(m):
    return m["ess"] is None or m["rhat"] is None or m["ess"] < 400 or m["rhat"] > 1.01


def effect_label(task, key):
    if key == "relative_risk":
        return "RR"
    return "ATE" if task in ("scenario3", "synthetic_continuous", "thesis_sim7") else "RD"


def effect_rows(studies):
    for study, rows in studies.items():
        if study == "pooled":
            continue
        for row in rows:
            fields = {k: v for k, v in row.items() if k not in ("metrics", "scoring", "warnings")}
            # Empty plus uint64 values would otherwise become imprecise floats in pandas.
            for key in ("model_seed", "mask_seed"):
                fields[key] = "" if fields[key] is None else str(fields[key])
            if row["status"] != "completed":
                yield dict(study=study, **fields)
                continue
            for name, target in row["scoring"]["targets"].items():
                m = row["metrics"][name]
                yield dict(
                    study=study,
                    **fields,
                    quantity=name,
                    target=target,
                    **m,
                    flagged=flagged(m),
                    covered=row["scoring"]["estimates"][name]["covered"],
                    n_warnings=len(row["warnings"]),
                )


def aggregate_tables(studies, output):
    groups = {stage: aggregate(rows) for stage, rows in studies.items()}
    write_json(output / "groups.json", groups)
    table = []
    lines = []
    for stage, items in groups.items():
        lines.extend(
            [
                f"## {STUDIES[stage]}",
                "",
                "| Workflow | n | Policy | Complete / planned | Failed | Incomplete | Any warnings | Sum of run times (s) | Max RSS (MiB) |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for group in items:
            task = group["scenario"]
            prefix = f"| {TITLES[task]} | {group['n']} | {group['policy']} |"
            lines.append(
                f"{prefix} {group['completed']} / {group['attempted']} | {group['failed']} | "
                f"{group['incomplete']} | {group['warnings']} | {number(group['runtime_seconds'])} | "
                f"{number(group['peak_memory_mib'])} |"
            )
        lines.extend(
            [
                "",
                "| Workflow | Policy | Effect | Target | Estimate | Bias | RMSE | SD | Coverage | Width | Median ESS | Min ESS | Max R-hat | Mean MCSE | Flags |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for group in items:
            task = group["scenario"]
            fields = {k: v for k, v in group.items() if k != "effects"}
            for name, m in group["effects"].items():
                label = effect_label(task, name)
                table.append(dict(study=stage, **fields, quantity=name, **m))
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
                        "ess_min",
                        "rhat_max",
                        "mcse_mean",
                        "n_flagged",
                    )
                ]
                lines.append(
                    f"| {TITLES[task]} | {group['policy']} | {label} | " + " | ".join(values) + " |"
                )
        lines.append("")
    frame = pd.DataFrame(table)
    frame.to_csv(output / "groups.csv", index=False)
    return lines, frame


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D6E2E7", lw=0.65)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9CB0BA")
    ax.tick_params(labelsize=9, color="#9CB0BA", labelcolor=INK)


def intervals(frame, key, output):
    tasks = [s for s in BENCHMARKS if effect_label(s, "ate") == "RD" or key == "ate"]
    columns = len(tasks) // 2
    fig, axes = plt.subplots(2, columns, figsize=(5.5 * columns, 8.1))
    for i, (ax, task) in enumerate(zip(axes.ravel(), tasks, strict=True)):
        subset = frame[(frame.scenario == task) & (frame.quantity == key)]
        target = subset.target.unique().item()
        ax.axhline(target, color=INK, ls="--", lw=1.35)
        for series, color in zip(("extended", "panel"), COLORS, strict=True):
            group = subset[subset.study == series]
            if group.empty:
                continue
            x = group.replicate
            ax.vlines(x, group.lower, group.upper, color=color, lw=1.45, alpha=0.74)
            ax.scatter(
                x, group["median"], s=26, color=color, edgecolors="white", linewidths=0.55, zorder=3
            )
            flag = group[group.flagged]
            ax.scatter(
                flag.replicate,
                flag["median"],
                s=90,
                edgecolors=MARK,
                linewidths=1.5,
                facecolors="none",
                zorder=4,
            )
        ids = subset.replicate
        ticks = sorted(ids.unique()) if ids.max() <= 10 else [1, 5, 10, 15, 20, 25]
        ax.set_xticks(ticks)
        ax.set_xlim(0.3, ids.max() + 0.7)
        ax.set_title(
            f"{TITLES[task]}   ·   n = {subset.n.unique().item()}",
            loc="left",
            color=INK,
            weight="bold",
            fontsize=12,
            pad=10,
        )
        ax.set_ylabel(f"{effect_label(task, key)}   ·   target {target:.4g}", color=INK)
        if i >= columns:
            ax.set_xlabel("Replicate ID", color=INK)
        style(ax)
    title = "Treatment effects" if key == "ate" else "Marginal risk ratios"
    fig.suptitle(
        title + "   ·   posterior medians and 95% intervals",
        fontsize=18,
        weight="bold",
        color=INK,
        y=0.976,
    )
    handles = [Line2D([], [], marker="o", color=c, lw=1.3) for c in COLORS]
    handles += [
        Line2D([], [], ls="--", color=INK),
        Line2D([], [], ls="", marker="o", mec=MARK, mfc="none", mew=1.5, ms=9),
    ]
    fig.legend(
        handles,
        ["Initial cohort", "Additional cohort", "Population target", "R-hat or ESS flag"],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncols=4,
    )
    fig.tight_layout(rect=(0.008, 0.01, 0.99, 0.877), h_pad=2.1, w_pad=2)
    fig.savefig(output / f"{key}.png", dpi=135)
    plt.close(fig)


def mixing(frame, output):
    labels = []
    colors = ["#59849C", "#067266", "#963B67", "#6356A3", "#D68128", "#4F773F"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), sharey=True)
    for ax, study, title in zip(
        axes,
        ("registered", "extended"),
        ("Registered   ·   1,000 sweeps", "Follow-up   ·   6,000 sweeps"),
        strict=True,
    ):
        data = frame[(frame.study == study) & (frame.quantity == "ate")]
        ax.axvline(400, ls="--", lw=1, color=INK)
        ax.axhline(1.01, ls="--", lw=1, color=INK)
        for task, color in zip(BENCHMARKS, colors, strict=True):
            subset = data[data.scenario == task]
            marker = "^" if "synthetic" in task else "o"
            obj = ax.scatter(
                subset.ess,
                subset.rhat,
                color=color,
                label=TITLES[task],
                marker=marker,
                s=62,
                edgecolor="white",
                lw=0.65,
                zorder=3,
                alpha=0.9,
            )
            if study == "registered":
                labels.append(obj)
        ax.set_xscale("log")
        ax.set_xlim(8, 6500)
        ax.set_yscale(
            "function",
            functions=(lambda y: np.arcsinh((y - 1) / 0.005), lambda v: 1 + 0.005 * np.sinh(v)),
        )
        ax.set_ylim(0.997, 1.24)
        ax.set_yticks([1.0, 1.005, 1.01, 1.02, 1.05, 1.10, 1.20])
        n = int(data.flagged.sum())
        ax.set_title(
            f"{title}   ·   {n}/{len(data)} flagged", color=INK, loc="left", fontsize=12, pad=9
        )
        ax.set_xlabel("Bulk effective sample size   ·   log scale", color=INK)
        style(ax)
    axes[0].set_ylabel("Rank split R-hat   ·   expanded near 1", color=INK)
    fig.suptitle(
        "Effect diagnostics on identical datasets and seeds",
        weight="bold",
        fontsize=17,
        y=0.98,
        color=INK,
    )
    fig.legend(
        handles=labels, ncols=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 0.92)
    )
    fig.tight_layout(rect=(0.01, 0.02, 0.99, 0.80))
    fig.savefig(output / "mixing.png", dpi=140)
    plt.close(fig)


def high_dimension(home, studies, output):
    records = []
    for cohort in ("registered", "extended", "single_start", "panel", "conditional"):
        for run in studies.get(cohort, []):
            if run["scenario"] != "scenario3" or run["status"] != "completed":
                continue
            fit = FitResult.load(home / "runs" / run["run_id"])
            for i, ate in enumerate(fit.samples["ate"]):
                trace = fit.trace[i, fit.config.burn_in :]
                moves = np.count_nonzero(np.diff(trace[:, 1:4], axis=0), axis=0)
                records.append(
                    dict(
                        study=cohort,
                        run_id=run["run_id"],
                        replicate=run["replicate"],
                        chain=i + 1,
                        ate_median=np.median(ate),
                        ll_mean=trace[:, 0].mean(),
                        **{
                            f"{key}_changes": x
                            for key, x in zip(("theta", "psi", "omega"), moves, strict=True)
                        },
                        theta_start=trace[0, 1],
                        theta_end=trace[-1, 1],
                    )
                )
    if records:
        pd.DataFrame(records).to_csv(output / "scenario3_chains.csv", index=False)
    if not {"extended", "single_start"} <= set(studies):
        return
    frame = pd.DataFrame(records)
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.2), sharey="row", sharex=True)
    for replicate, (top, bottom) in enumerate(axes.T, 1):
        for i, (study, c) in enumerate(zip(("extended", "single_start"), COLORS, strict=True)):
            part = frame[(frame.study == study) & (frame.replicate == replicate)]
            for ax, measurement in ((top, part.ate_median), (bottom, part.ll_mean)):
                ax.scatter(
                    part.chain + (2 * i - 1) * 0.115,
                    measurement,
                    color=c,
                    edgecolor="white",
                    linewidth=0.8,
                    s=77,
                    zorder=3,
                )
        top.axhline(1.503, ls="--", lw=1, color=INK)
        top.set_title(f"Replicate {replicate}", loc="left", color=INK, weight="bold")
        bottom.set_xlabel("Chain")
        bottom.set_xticks([1, 2, 3, 4])
        for ax in (top, bottom):
            ax.set_xlim(0.55, 4.45)
            ax.margins(y=0.12)
            ax.ticklabel_format(style="plain", useOffset=False)
            style(ax)
    axes[0, 0].set_ylabel("Median ATE")
    axes[1, 0].set_ylabel("Mean complete-data log likelihood")
    fig.suptitle(
        "Scenario 3   ·   sensitivity to the initial partition",
        color=INK,
        fontsize=17,
        weight="bold",
        y=0.985,
    )
    handles = [Line2D([], [], color=c, marker="o", lw=0) for c in COLORS]
    handles.append(Line2D([], [], ls="--", color=INK))
    fig.legend(
        handles,
        ["Initial counts (2, 2, 2)", "One initial path", "Target 1.503"],
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        frameon=False,
    )
    fig.tight_layout(rect=(0.01, 0.02, 0.99, 0.825))
    fig.savefig(output / "sensitivity.png", dpi=140)
    plt.close(fig)


def prose(rows, table):
    lines = [
        "# CDP scientific validation",
        "",
        "The ledger has one row per scored effect and fit. The same data are revisited "
        "for sensitivity checks. The initial and additional cohorts use disjoint replicate IDs. "
        "The pooled section combines only their 6,000-sweep fits.",
        "",
    ]
    for stage in ("registered", "extended", "panel", "pooled", "conditional", "thesis"):
        if stage not in rows:
            continue
        cohort = rows[stage]
        completed = [r for r in cohort if r["status"] == "completed"]
        flags = sum(flagged(r["metrics"]["ate"]) for r in completed)
        lines.append(
            f"- {STUDIES[stage]} had {len(completed)}/{len(cohort)} completed fits. "
            f"{flags} had an ATE flag. {sum(bool(r['warnings']) for r in completed)} had at least one warning."
        )
        if stage in ("registered", "panel"):
            subset = table[(table.study == stage) & table.scenario.str.startswith("synthetic")]
            for group in subset.itertuples():
                label = effect_label(group.scenario, group.quantity)
                bound = {"ATE": 0.40, "RD": 0.12, "RR": 0.55}[label]
                state = "passed" if abs(group.bias) <= bound else "failed"
                lines.append(
                    f"  - {TITLES[group.scenario]} {label} {state} the bias screen "
                    f"({group.bias:+.4f}, absolute limit {bound:.2f})."
                )
    lines.extend(
        [
            "",
            "## Reading the results",
            "",
            "Point estimates are posterior medians averaged over completed fits. Bias uses estimate "
            "minus target. SD is the sample deviation across replicate medians. Width is the mean "
            "95% interval width. Coverage is a proportion. MCSE describes the per-fit posterior mean. "
            "Flags count missing R-hat, R-hat over 1.01, missing bulk ESS or bulk ESS below 400. "
            "Other parameters and tail ESS contribute to the separate warning count.",
            "",
            "The registered study used four 1,000-sweep chains per dataset with 300 discarded. "
            "The follow-up used four 6,000-sweep chains, discarded 1,500 and changed to a "
            "design-preconditioned symmetric proposal. The two changes cannot be attributed separately. "
            "A single start refers to one initial path in each of four chains. "
            "The optional conditional proposal integrates the new covariate leaf analytically "
            "during allocation. Its fits are scored separately.",
            "",
            "Sim-7 is an independent reconstruction with four continuous covariates and two response components. "
            "It uses the extended settings and the rounded target 1.503. Scenario 3 has 84 covariates. "
            "No Sim-7 estimates enter the original-file results.",
            "",
            "The matched comparisons have 81 effects from one chain per policy. R-hat is unavailable. "
            "These are Python implementations of two policy choices. MATLAB was unavailable. "
            "The small cohorts and cluster mixing issues preclude a paper-level replication or "
            "a claim of calibrated coverage. Process peak RSS includes the worker's earlier tasks.",
            "",
        ]
    )
    return lines


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ledger", type=Path, default=ledger_path())
    cli.add_argument("--stages", nargs="+", choices=list(STUDIES)[:-1], default=list(STUDIES)[:-1])
    cli.add_argument("--output", type=Path, help="A new folder, default under comparisons")
    args = cli.parse_args()
    home = storage_root()
    sources = read_studies(args.ledger)
    studies, evidence = read_ledger(home, sources, args.stages)
    output = args.output or home / "comparisons" / unique_id("validation")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "index.json", evidence)
    records = pd.DataFrame(effect_rows(studies))
    records.to_csv(output / "fits.csv", index=False)
    tables, frame = aggregate_tables(studies, output)
    lines = prose(studies, frame)
    statuses = Counter(records.drop_duplicates("run_id").status)
    if set(statuses) == {"completed"}:
        if "extended" in studies:
            for key in ("ate", "relative_risk"):
                intervals(records, key, output)
                lines += [f"![Median and credible intervals for {key}]({key}.png)", ""]
        if {"registered", "extended"} <= set(studies):
            mixing(records, output)
            lines += [
                "![Bulk ESS and rank split R-hat](mixing.png)",
                "",
                "Both axes expand the region near the thresholds. Each point is a single effect series. "
                "The dashed lines mark the prespecified limits.",
                "",
            ]
        high_dimension(home, studies, output)
        if (output / "sensitivity.png").exists():
            lines += [
                "![Sensitivity to initialization](sensitivity.png)",
                "",
                "The same chain indices appear in both rows. "
                "Use [chain measurements](scenario3_chains.csv) for exact values and changes in counts. "
                "Likelihood conditions on the occupied path and the current data. Use it to diagnose mixing.",
                "",
            ]
    else:
        lines.extend(["Plots withheld because this ledger includes unfinished or failed runs.", ""])
    lines += tables + [
        "## Evidence",
        "",
        "See [per-fit data](fits.csv), [machine-readable metrics](groups.json), "
        "[group table](groups.csv) and [batch identities](index.json).",
        "",
    ]
    for stage, batches in evidence.items():
        lines.extend([f"### {STUDIES[stage]}", ""])
        lines.extend(
            f"- [{label} · {batch}](../{batch}/report.md)" for label, batch in batches.items()
        )
        lines.append("")
    write_text(output / "report.md", "\n".join(lines))
    print(output, dict(statuses))


if __name__ == "__main__":
    main()
