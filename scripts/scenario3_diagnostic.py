"""Compare Gaussian allocations and check the outcomes conditional on terminal psi."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from partition_odds import conditional_odds, leaf_alternatives, leaf_disagreement, self_check
from study_ledger import read_studies
from threadpoolctl import threadpool_limits
from validation_report import INK, style

from cdp.experiments.comparison import aggregate
from cdp.experiments.storage import (
    read_json,
    sha256,
    storage_root,
    unique_id,
    write_json,
    write_text,
)
from cdp.results import FitResult

LABELS = dict(
    prior="Prior leaf",
    conditional="Conditional leaf",
    block="Conditional + outcome move",
    block_treatment="Conditional + both moves",
    single="Prior leaf, one start path",
    block_single="Conditional + parent, one start path",
)
COLORS = ("#1A6B77", "#7045A9", "#B44916", "#326ABC")


def designs(home, manifest, fit):
    cfg = fit.config
    reference = manifest["dataset"]
    assert reference["n"] == 250 and cfg.outcome_type == "continuous" and not cfg.matlab
    assert cfg.standardize and not cfg.scaled and cfg.beta_variance == 4
    assert cfg.sigma_shape == cfg.sigma_scale == cfg.alpha_shape == cfg.alpha_rate == 1
    assert cfg.n_chains == 4 and cfg.n_iterations == 6000 and cfg.burn_in == 1500
    path = home / "datasets" / reference["original"]
    assert sha256(path) == reference["sha256"]
    raw = np.loadtxt(path, delimiter=",")
    assert raw.shape == (250, 86)
    design = np.column_stack([np.ones(250), raw[:, :-1]])
    z = design[:, 42:]
    z -= z.mean(axis=0)
    z /= z.std(axis=0, ddof=1)
    center = np.linalg.lstsq(design, raw[:, -1], rcond=None)[0]
    np.testing.assert_allclose(center, fit.info["prior_beta"], rtol=1e-10, atol=1e-10)
    return design, raw[:, -1] - design @ center


def chain_rows(home, label, row, seen):
    path = home / "runs" / row["run_id"]
    manifest = read_json(path / "manifest.json")
    fit = FitResult.load(path)
    design, residual = designs(home, manifest, fit)
    cfg = fit.config
    assert (cfg.parent_move_interval == 10) == label.startswith("block")
    assert cfg.treatment_move_interval == (10 if label == "block_treatment" else 0)
    assert (cfg.new_leaf == "prior") == (label in ("prior", "single"))
    assert (cfg.initial_clusters == (1, 1, 1)) == ("single" in label)
    signature = (manifest["dataset"]["input_sha256"], cfg.random_state)
    assert seen.setdefault(row["replicate"], signature) == signature
    assert cfg.a0 == cfg.b0 == cfg.tau0 == 1 and cfg.nu0 == 2 and cfg.mu0 == 0 and cfg.c0 == 0.5
    x = design[:, 2:]
    # A change of sign only reverses the ordering, leaving the set of cuts intact.
    score = np.linalg.svd(x[:, 40:], full_matrices=False)[0][:, 0]
    partitions = []
    records = []
    for i, draws in enumerate(fit.samples["ate"]):
        complete = sorted((path / "checkpoints" / f"chain-{i:03d}").glob("*.npz"))[-1]
        assert sha256(complete) == complete.stem.split("-")[-1]
        with np.load(complete, allow_pickle=False) as payload:
            assert len(payload["trace"]) == 6000
            np.testing.assert_array_equal(payload["trace"], fit.trace[i])
            theta, psi, omega = payload["z"].T
            partitions.append(omega)
            split, merge = leaf_alternatives(x, 40, score, psi, omega, payload["alpha"][2])
        trace = fit.trace[i, cfg.burn_in :]
        counts = trace[:, 1:4]
        changes = np.count_nonzero(np.diff(counts, axis=0), axis=0)
        k, ell, h = map(int, counts[-1])
        assert k == len(np.unique(theta)) and ell == len(np.unique(psi))
        odds = conditional_odds(design, residual, psi) if ell <= 8 else {}
        records.append(
            dict(
                method=label,
                replicate=row["replicate"],
                run_id=row["run_id"],
                chain=i + 1,
                ate_median=float(np.median(draws)),
                log_likelihood=float(trace[:, 0].mean()),
                theta=k,
                psi=ell,
                omega=h,
                mean_theta=counts[:, 0].mean(),
                mean_psi=counts[:, 1].mean(),
                mean_omega=counts[:, 2].mean(),
                split_candidates=len(split),
                merge_candidates=len(merge),
                best_split_log10=float(split.max()) if len(split) else None,
                best_merge_log10=float(merge.max()) if len(merge) else None,
                strong_alternative=bool(np.any(split > 2) or np.any(merge > 2)),
                theta_changes=changes[0],
                psi_changes=changes[1],
                omega_changes=changes[2],
                fraction_one=float(np.mean(counts[:, 0] == 1)),
                **odds,
                disagreement=bool(k > 1 and odds["p_one"] > 0.99) if odds else None,
            )
        )
    for record, error in zip(records, leaf_disagreement(np.asarray(partitions)), strict=True):
        yield dict(record, pair_disagreement=error)


def collect(home, initial, treatment=False):
    ledger = read_studies()

    def batch(stage, case):
        return read_json(home / "comparisons" / ledger[stage] / "index.json")[case]

    plans = dict(
        prior=[batch("extended", "scenario3")],
        conditional=[batch("conditional", "scenario3")],
        block=[batch("parent", "block")],
        single=[batch("single_start", "scenario3")],
        block_single=[batch("parent", "block_one_path")],
    )
    if not initial:
        plans["prior"].append(batch("panel", "scenario3"))
        for key in ("conditional", "block"):
            plans[key].append(batch("parent_panel", key))
    if treatment:
        plans["block_treatment"] = [ledger["treatment"]]
        if not initial and ledger.get("treatment_panel"):
            plans["block_treatment"].append(ledger["treatment_panel"])
    seen = {}
    chains = []
    groups = {}
    effects = []
    for label, keys in plans.items():
        series = []
        for key in keys:
            result = read_json(home / "comparisons" / key / "summary.json")
            assert not result["excluded"]
            for row in result["runs"]:
                if row["status"] != "completed":
                    raise ValueError(f"Review incomplete run {row['run_id']}")
                series.append(row)
                chains.extend(chain_rows(home, label, row, seen))
                m = row["metrics"]["ate"]
                effects.append(
                    dict(
                        method=label,
                        replicate=row["replicate"],
                        run_id=row["run_id"],
                        warnings=len(row["warnings"]),
                        **m,
                    )
                )
        assert sorted(row["replicate"] for row in series) == list(
            range(1, 4 if len(keys) == 1 else 11)
        )
        groups[label] = {"initial": aggregate(series[:3])[0], "all": aggregate(series)[0]}
        if len(keys) == 2:
            groups[label]["additional"] = aggregate(series[3:])[0]
        print("Checked", label, len(series), "fits", flush=True)
    return plans, pd.DataFrame(chains), pd.DataFrame(effects), groups


def plot(chains, effects, out):
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.7), sharex=True)
    methods = [key for key in LABELS if key in set(effects.method) and "single" not in key]
    colors = COLORS[: len(methods)]
    for j, (method, color) in enumerate(zip(methods, colors, strict=True)):
        subset = effects[effects.method == method]
        off = (j - (len(methods) - 1) / 2) * 0.20
        for ax, measure in zip(axes[:2], ("ess", "rhat"), strict=True):
            ax.scatter(
                subset.replicate + off,
                subset[measure],
                s=57,
                color=color,
                zorder=3,
                edgecolors="white",
                lw=0.7,
            )
        for r in chains[(chains.method == method) & (chains.psi.between(2, 8))].itertuples():
            axes[2].scatter(
                r.replicate + off + (r.chain - 2.5) * 0.044,
                r.log10_split_odds,
                marker="o" if r.theta == 1 else "x",
                color=color,
                s=30,
                linewidths=1.2,
                alpha=0.86,
            )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Bulk ESS   ·   log scale")
    axes[0].axhline(400, color=INK, ls="--", lw=1)
    axes[1].set_ylabel("Rank split R-hat")
    axes[1].axhline(1.01, color=INK, ls="--", lw=1)
    axes[2].set_ylabel("Log₁₀ odds of multiple roots")
    axes[2].axhline(0, color=INK, ls="--", lw=1)
    axes[2].set_xticks(sorted(effects.replicate.unique()))
    axes[2].set_xlabel("Scenario 3 replicate ID")
    for ax, title in zip(
        axes,
        [
            "ATE effective sample size",
            "ATE agreement across four chains",
            "Outcome grouping given each chain’s final treatment partition",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=11, pad=9)
        style(ax)
        ax.set_xlim(0.45, effects.replicate.max() + 0.55)
    fig.suptitle(
        "Scenario 3   ·   250 observations and 84 covariates",
        color=INK,
        fontsize=17,
        weight="bold",
        y=0.982,
    )
    handles = [Line2D([], [], ls="", marker="o", color=color) for color in colors]
    fig.legend(
        handles,
        [LABELS[m] for m in methods],
        frameon=False,
        ncols=2 if len(methods) == 4 else 3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
    )
    fig.text(
        0.5,
        0.012,
        "Bottom panel only     ●   One fitted root       ×   Multiple fitted roots       Lower values favor one root",
        color=INK,
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.012, 0.04, 0.99, 0.875 if len(methods) == 4 else 0.9), h_pad=1.6)
    fig.savefig(out / "diagnostics.png", dpi=145)
    plt.close(fig)


def report(out, chains, effects, groups):
    lines = [
        "# Scenario 3 conditional allocation check",
        "",
        "The main comparisons use four chains, 6,000 sweeps and 900 retained ATEs per chain. "
        "A parent move updates the outcome parent of an intact treatment cluster every tenth sweep. "
        "Rows labelled one start path initialize all levels with one cluster. The remaining cases "
        "start with up to two children per parent. See the [chain ledger](chains.csv) and [per-fit results](effects.csv).",
        "",
        "![Comparison of mixing and conditional posterior probabilities](diagnostics.png)",
        "",
        "The first two panels contain one point per fit. The lines mark the ESS 400 and R-hat 1.01 "
        "screens. The bottom panel contains one point per final chain state where a choice was possible. "
        "Its line at zero represents equal odds. A cross indicates more than one sampled outcome cluster.",
        "",
        "## ATE estimates",
        "",
        "| Method | Cohort | Complete | Mean median | Bias | RMSE | SD | Coverage | Width | Median ESS | Min ESS | Max R-hat | Mean MCSE | Flags | Any warning | Run seconds | Peak MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if "block_treatment" in groups:
        lines[4:4] = [
            "The method with both updates also selects a covariate cluster every tenth sweep and "
            "updates its treatment parent within the outcome cluster. This uses Pólya–Gamma "
            "augmentation to integrate the treatment regression coefficients. The procedure "
            "leaves the target distribution unchanged.",
            "",
        ]
    for method, cohorts in groups.items():
        for cohort in ("initial", "additional", "all"):
            if cohort not in cohorts or (cohort == "all" and "additional" not in cohorts):
                continue
            g = cohorts[cohort]
            m = g["effects"]["ate"]
            values = " | ".join(
                f"{m[k]:.5g}"
                for k in (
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
            )
            lines.append(
                f"| {LABELS[method]} | {cohort} | {g['completed']}/{g['attempted']} | {values} | {g['warnings']} | {g['runtime_seconds']:.1f} | {g['peak_memory_mib']:.1f} |"
            )
    lines.extend(
        [
            "",
            "The initial cases are IDs 1–3. Additional cases are IDs 4–10. The all rows combine these "
            "disjoint cohorts, counting each fit once per method. The score target is 1.503. Time sums "
            "worker elapsed seconds. All stored warnings remain available in the run reports.",
            "",
            "## Conditional evidence",
            "",
            "For each terminal treatment partition, enumerate all ways of grouping its intact "
            "clusters under outcome parents. Integrate both relevant concentrations and Gaussian "
            "parameters. The empirical prior centers are held fixed. Strong disagreement means the "
            "actual endpoint has multiple outcome clusters and P(one cluster | treatment partition, data) "
            "exceeds 0.99. The result conditions on a sampled lower partition. It cannot establish "
            "the unconditional distribution of the number of roots or exploration at lower levels.",
            "",
            "| Method | Chains | Forced one | Max log10 split odds | Multi-root endpoints | Strong disagreements | Mean fraction of retained sweeps with one root | Count changes θ / ψ / ω |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for method, label in LABELS.items():
        data = chains[chains.method == method]
        if data.empty:
            continue
        changes = " / ".join(str(data[f"{k}_changes"].sum()) for k in ("theta", "psi", "omega"))
        lines.append(
            f"| {label} | {len(data)} | {sum(data.psi == 1)} | {data.log10_split_odds.max():.4g} | {sum(data.theta > 1)} | {data.disagreement.sum()} | {data.fraction_one.mean():.5g} | {changes} |"
        )
    lines.extend(
        [
            "",
            f"The largest absolute change in a log integral between quadrature resolutions "
            f"was {chains.max_log_integral_error.max():.4g}. "
            "A single treatment cluster forces exactly one parent. Forced states do not appear in "
            "the odds plot. Cases above the preregistered eight-group threshold are listed here.",
            "",
        ]
    )
    skipped = chains[chains.psi > 8]
    if skipped.empty:
        lines.append("No cases exceeded eight groups.")
    for r in skipped.itertuples():
        lines.append(f"- {r.run_id}, chain {r.chain} had {r.psi} treatment groups.")
    lines.extend(
        [
            "",
            "## Movement and occupancy after warmup",
            "",
            "Means average all retained sweeps and chains. Count changes exclude the burn-in boundary. "
            "Log likelihood conditions on the parameters and allocations of each subject. It is not "
            "a model comparison score. Membership can change with fixed counts.",
            "",
            "| Method | Cohort | Chains | Changes θ / ψ / ω | Mean counts θ / ψ / ω | Mean log likelihood |",
            "|---|---|---:|---|---|---:|",
        ]
    )
    for method in groups:
        data = chains[chains.method == method]
        for label, section in (
            ("initial", data[data.replicate <= 3]),
            ("additional", data[data.replicate > 3]),
            ("all", data),
        ):
            if section.empty or (label == "all" and data.replicate.max() <= 3):
                continue
            depths = ("theta", "psi", "omega")
            changes = " / ".join(str(section[f"{k}_changes"].sum()) for k in depths)
            sizes = " / ".join(f"{section[f'mean_{k}'].mean():.3f}" for k in depths)
            lines.append(
                f"| {LABELS[method]} | {label} | {len(section)} | {changes} | {sizes} | {section.log_likelihood.mean():.2f} |"
            )
    lines.extend(
        [
            "",
            "## Covariate partitions at the chain endpoints",
            "",
            "Integrate leaf parameters while holding outcome and treatment groups and the terminal "
            "leaf concentration fixed. Check every sibling merger and every split ordered by the "
            "first principal component of standardized continuous X. Strong means some alternative "
            "has posterior odds above 100 to 1 against the fitted partition. Pair disagreement is "
            "the average fraction of subject pairs grouped together in one chain and apart in "
            "another. This checks a limited set of alternatives.",
            "",
            "| Method | Endpoints | Cuts | Mergers | Maximum log10 split odds | Maximum log10 merge odds | Strong alternatives | Pair disagreement |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in groups:
        data = chains[chains.method == method]
        scores = [data[key].max() for key in ("best_split_log10", "best_merge_log10")]
        maxima = " | ".join(f"{value:.4g}" if pd.notna(value) else "—" for value in scores)
        lines.append(
            f"| {LABELS[method]} | {len(data)} | {data.split_candidates.sum()} | {data.merge_candidates.sum()} | {maxima} | {data.strong_alternative.sum()} | {data.pair_disagreement.mean():.2%} |"
        )
    lines.extend(["", "[Batch IDs](index.json) · [Numerical group results](groups.json)", ""])
    write_text(out / "report.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", action="store_true", help="Only the first three replicate IDs")
    parser.add_argument(
        "--treatment", action="store_true", help="Add the treatment partition study"
    )
    args = parser.parse_args()
    home = storage_root()
    with threadpool_limits(1):
        tests = self_check()
        plans, chains, effects, groups = collect(home, args.initial, args.treatment)
    out = (
        home
        / "comparisons"
        / unique_id("treatment-partitions" if args.treatment else "outcome-partitions")
    )
    out.mkdir()
    write_json(out / "index.json", plans)
    write_json(out / "numerical_checks.json", tests)
    chains.to_csv(out / "chains.csv", index=False)
    effects.to_csv(out / "effects.csv", index=False)
    write_json(out / "groups.json", groups)
    plot(chains, effects, out)
    report(out, chains, effects, groups)
    print(out, flush=True)


if __name__ == "__main__":
    main()
