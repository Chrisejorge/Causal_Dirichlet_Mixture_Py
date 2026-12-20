"""Compare selected published experimental summaries with n=100 Python cohorts."""

from pathlib import Path

import numpy as np
import yaml
from study_ledger import read_studies
from validation_report import TITLES, effect_label

from cdp.config import ModelConfig
from cdp.experiments.comparison import aggregate
from cdp.experiments.configuration import load_config
from cdp.experiments.storage import (
    identity,
    read_json,
    sha256,
    storage_root,
    unique_id,
    write_json,
    write_text,
)

# Lin's thesis, Chapter 4, Tables 4.4 and 4.5, CDP rows only.
REFERENCE = {
    ("scenario1", "ate"): (0.0743, 0.0957),
    ("scenario1", "relative_risk"): (0.2966, 0.3879),
    ("scenario1_mar", "ate"): (0.0727, 0.1000),
    ("scenario1_mar", "relative_risk"): (0.3233, 0.4700),
    ("thesis_sim7", "ate"): (0.4477, 0.6097),
}
ROOT = Path(__file__).resolve().parents[1]
THESIS = "a300e45de6dc24febded93a146b59ed86a8d7d88065348bd69595c8c9f9187f3"


def compare_errors(medians, metrics):
    errors = np.asarray(medians, dtype=np.float64) - metrics["target"]
    mae = float(np.abs(errors).mean())
    bias, rmse, sd = (metrics[k] for k in ("bias", "rmse", "empirical_sd"))
    np.testing.assert_allclose(
        [errors.mean(), rmse**2],
        [bias, bias**2 + (len(errors) - 1) / len(errors) * sd**2],
        atol=1e-12,
        rtol=0,
    )
    if not abs(bias) <= mae + 1e-12 or mae > rmse + 1e-12:
        raise ValueError("Absolute bias, mean absolute error and RMSE inconsistent")
    return dict(**metrics, mae=mae, absolute_bias=abs(bias))


def check_pairs(home, ledger):
    store = home / "comparisons"
    plans = {
        k: v
        for k, v in read_json(store / ledger["launchers"] / "index.json").items()
        if k.startswith("scenario1")
    }
    plans.update({"thesis_sim7_" + k: v for k, v in ledger["sim7_budget"].items()})
    earlier = read_json(store / ledger["thesis"]["thesis_sim7"] / "summary.json")["runs"]

    def manifest(row):
        return read_json(home / "runs" / row["run_id"] / "manifest.json")

    signatures, rows = {}, []
    for row in earlier:
        info = manifest(row)
        signatures["thesis_sim7", row["replicate"]] = (info["dataset"], info["model_seed"], None)
    if len(signatures) != 10 or len(plans) != 6:
        raise ValueError("Expected the ten earlier synthetic inputs and six matched batches")
    for label, key in plans.items():
        scenario, policy = label.rsplit("_", 1)
        summary = read_json(store / key / "summary.json")
        if summary["excluded"] or sorted(r["replicate"] for r in summary["runs"]) != list(
            range(1, 11)
        ):
            raise ValueError(f"Missing or excluded replicate in {key}")
        exp = load_config(
            ROOT
            / "configs/experiments"
            / ("thesis_sim7_paper.yaml" if scenario == "thesis_sim7" else f"paper_{scenario}.yaml")
        )
        for row in summary["runs"]:
            rep = row["replicate"]
            info = manifest(row)
            signature = info["dataset"], info["model_seed"], info["mask_seed"]
            if signature != signatures.setdefault((scenario, rep), signature):
                raise ValueError(f"Data or seeds changed on {scenario} ID {rep}")
            folder = home / "runs" / row["run_id"]
            settings = yaml.safe_load((folder / "config.yaml").read_text())
            expected = exp.settings(100, rep)
            model = ModelConfig(**{**expected["model"], "backend": "numba", "policy": policy})
            if (
                row["status"] != "completed"
                or row["n"] != 100
                or row["policy"] != policy
                or row["scenario"] != scenario
                or info["batch_id"] != key
                or info["model_seed"] != model.random_state
                or identity(settings) != info["config_sha256"]
                or ModelConfig(**settings["model"]) != model
                or len(model.effect_iterations) != 81
                or model.n_chains != 1
            ):
                raise ValueError(
                    f"Incomplete or mismatched run {folder}. Inspect its batch report."
                )
            rows.append(row)
    if len(signatures) != 30 or len({r["run_id"] for r in rows}) != 60:
        raise ValueError("Unexpected input pairs or duplicate IDs")
    return plans, rows


def main():
    ledger, home = read_studies(), storage_root()
    if sha256(home / "references/02whole.pdf") != THESIS:
        raise ValueError("Thesis differs from the archived reference")
    plans, rows = check_pairs(home, ledger)
    groups = aggregate(rows)
    measured = []
    lines = [
        "# Chapter 4 experimental comparisons",
        "",
        "See [Tables 4.4 and 4.5 in Lin’s thesis](https://opus.lib.uts.edu.au/bitstream/10453/147357/2/02whole.pdf#page=98). "
        "The last two columns transcribe the CDP entries. The corresponding datasets, masks, "
        "RNG streams and aggregation code are unconfirmed. The table compares error scales only.",
        "",
        "Each row uses ten posterior medians from n=100 datasets. MAE averages their absolute "
        "errors. Absolute bias takes the absolute value after averaging signed errors. The two "
        "operations can give different values. ESD is the sample SD of the medians. The printed "
        "Abias definition does not fully specify the order of aggregation.",
        "",
        "| Workflow | Effect | Policy in Python | MAE | Absolute bias | ESD | Printed Abias | Printed ESD |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        scenario, policy = g["scenario"], g["policy"]
        cohort = [r for r in rows if r["scenario"] == scenario and r["policy"] == policy]
        for name, metrics in g["effects"].items():
            errors = compare_errors([r["metrics"][name]["median"] for r in cohort], metrics)
            a, s = REFERENCE[scenario, name]
            measured.append(
                dict(
                    scenario=scenario,
                    policy=policy,
                    effect=name,
                    reference_abias=a,
                    reference_esd=s,
                    **errors,
                )
            )
            lines.append(
                f"| {TITLES[scenario]} | {effect_label(scenario, name)} | {policy} | "
                f"{errors['mae']:.4f} | {errors['absolute_bias']:.4f} | {errors['empirical_sd']:.4f} | {a:.4f} | {s:.4f} |"
            )
    lines += [
        "",
        "The 40 Scenario 1 runs also appear in the paired launcher report. The remaining 20 runs "
        "reuse the four-covariate synthetic Sim-7 datasets from the multichain study. The "
        "84-covariate Scenario 3 files have a different design. The source comparison for "
        "artificial missingness initializes from the hidden values.",
        "",
        "All 60 fits completed and raised warnings. One chain and 81 evaluations give limited "
        "tail information and no between-chain R-hat. Runtime differences from the thesis "
        "cannot be attributed to the algorithm with different hardware and software.",
        "",
        "| Workflow | Policy in Python | Effect | Bias | RMSE | Coverage | Width | Median ESS | MCSE | Seconds | Peak MiB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        for name, m in g["effects"].items():
            sc = g["scenario"]
            lines.append(
                f"| {TITLES[sc]} | {g['policy']} | {effect_label(sc, name)} | {m['bias']:.4f} | "
                f"{m['rmse']:.4f} | {m['coverage']:.2f} | {m['interval_width']:.4f} | "
                f"{m['ess_median']:.1f} | {m['mcse_mean']:.4f} | {g['runtime_seconds']:.1f} | {g['peak_memory_mib']:.1f} |"
            )
    lines += [
        "",
        "Time sums fit durations within each workflow and policy. Both outcomes of a binary fit "
        "show the same duration. MCSE refers to the posterior mean. "
        "[Measurements](errors.json) · [Full statistics](groups.json)",
        "",
        *[f"- [{label}](../{key}/report.md)" for label, key in plans.items()],
        "",
    ]
    folder = home / "comparisons" / unique_id("thesis-tables")
    write_json(
        folder / "evidence.json",
        dict(
            batches=plans,
            thesis_sha256=THESIS,
            earlier=ledger["thesis"]["thesis_sim7"],
            run_ids=[r["run_id"] for r in rows],
        ),
    )
    write_json(folder / "groups.json", groups)
    write_json(folder / "errors.json", measured)
    write_text(folder / "report.md", "\n".join(lines))
    print(folder)


if __name__ == "__main__":
    main()
