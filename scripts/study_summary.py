"""Link the preserved CDP reports, recheck repeated fits and count each run ID once."""

from pathlib import Path

import numpy as np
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

ARRAYS = ("effects", "trace", "acceptance", "imputation_mean", "imputation_last", "missing_indices")
STUDIES = (
    ("effects", "Interactive interval and trace comparison", "index.html"),
    ("validation", "Scientific validation and sensitivities", "report.md"),
    ("thesis_tables", "Thesis Tables 4.4 and 4.5 and matched Python experiments", "report.md"),
    ("imputation", "Held-out covariate assessment", "report.md"),
    ("treatment_partitions", "Scenario 3 mixing checks", "report.md"),
    ("audit", "One-factor mathematical comparisons", "controlled.json"),
    ("octave_report", "Direct function checks with GNU Octave", "report.md"),
    ("octave_assignment", "Unmodified allocation and logistic functions", "checks.json"),
    ("octave_replay", "Reference predictions on 58 fitted states", "report.md"),
    ("octave_control", "Same states with stable control probabilities", "report.md"),
    ("control_precision", "Matched arrays and independent 50-digit calculation", "report.md"),
    ("policy_comparison", "Both Python policies at the original launcher sizes", "report.md"),
    ("full_grid", "Matched policy results at all supplied sample sizes", "report.md"),
    ("release_term", "SIGTERM recovery", "verification.json"),
    ("release_kill", "SIGKILL recovery", "verification.json"),
    ("grid_recovery", "Recovery checks on 20 interrupted Scenario 3 fits", "report.md"),
    ("api_check", "10,000-sweep public API and compiled implementation", "report.md"),
    ("integrity", "Input, source, checkpoint and posterior verification", "verification.json"),
)


def verify_repeats(home, ledger):
    store = home / "comparisons"
    grid = read_json(store / ledger["grid_check"] / "index.json")
    triples = {}
    for name, original in ledger["quick_initial"].items():
        release = ledger["quick_release"][name]
        meta = read_json(home / "runs" / original / "manifest.json")
        rows = read_json(store / grid[name] / "summary.json")["runs"]
        [compiled] = [
            r["run_id"] for r in rows if r["replicate"] == 1 and r["n"] == meta["dataset"]["n"]
        ]
        baseline = FitResult.load(home / "runs" / original)
        for key in (release, compiled):
            current = FitResult.load(home / "runs" / key)
            if current.info["preprocessing"] != baseline.info["preprocessing"]:
                raise ValueError(f"Inputs changed for {name}")
            for field in ARRAYS:
                np.testing.assert_array_equal(getattr(baseline, field), getattr(current, field))
        triples[name] = dict(initial=original, compiled=compiled, release=release)
    return dict(identical_arrays=ARRAYS, runs=triples)


def costs(home, ledger):
    store = home / "comparisons"

    def index(key):
        return read_json(store / ledger[key] / "index.json")

    primary = [k for stage in index("validation").values() for k in stage.values()]
    groups = {
        "Primary ledger": primary,
        "Gaussian parent sensitivity": [*index("parent").values(), *index("parent_panel").values()],
        "Treatment parent sensitivity": [ledger["treatment"], ledger["treatment_panel"]],
        "Sim-7 at the original sampling budget": list(ledger["sim7_budget"].values()),
        "Original launcher sizes": list(index("launchers").values()),
        "Additional original sizes": list(index("sample_sizes").values()),
        "Short grid check": list(index("grid_check").values()),
    }
    evidence = {}
    seen = set()
    for label, batches in groups.items():
        keys = []
        for batch in batches:
            keys.extend(read_json(store / batch / "manifest.json")["run_ids"])
        if seen.intersection(keys) or len(set(keys)) != len(keys):
            raise ValueError(f"Run IDs counted twice in {label}")
        seen.update(keys)
        statuses = [read_json(home / "runs" / key / "status.json") for key in keys]
        evidence[label] = dict(
            runs=keys,
            batches=batches,
            completed=sum(s["status"] == "completed" for s in statuses),
            failed=sum(s["status"] == "failed" for s in statuses),
            fits=len(keys),
            seconds=sum(s["runtime_seconds"] for s in statuses),
            peak=max(s.get("peak_memory_mib") or 0.0 for s in statuses),
            warnings=sum(s.get("n_warnings", 0) > 0 for s in statuses),
            first=min(s["started"] for s in statuses),
            last=max(s["finished"] for s in statuses),
        )
    return evidence


def main():
    home = storage_root()
    ledger = read_studies()
    checks = verify_repeats(home, ledger)
    totals = costs(home, ledger)
    store = home / "comparisons"
    out = store / unique_id("overview")
    links = {}
    lines = [
        "# Causal Dirichlet Mixture studies",
        "",
        "The independent numerical and synthetic bias checks passed. The main high-dimensional "
        "analysis had ATE flags in eight of ten multichain fits. Alternative transitions address "
        "some sources of slow mixing. Check the endpoint and convergence evidence before "
        "interpreting individual fits. Both comparison policies run in Python. Direct MATLAB "
        "parity and full paper reproduction remain unverified.",
        "",
        "## Evidence",
        "",
    ]
    for key, label, name in STUDIES:
        ref = Path(ledger[key]) / name
        links[key] = dict(path=str(ref), sha256=sha256(store / ref))
        lines.append(f"- [{label}](../{ref})")
    lines.extend(
        [
            "",
            "## Run accounting",
            "",
            "| Work | Completed | Failed | With warnings | Summed hours | Largest worker MiB |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, r in totals.items():
        lines.append(
            f"| {label} | {r['completed']}/{r['fits']} | {r['failed']} | {r['warnings']} | {r['seconds'] / 3600:.3f} | {r['peak']:.1f} |"
        )
    lines.extend(
        [
            "",
            "Time adds each fit's elapsed duration. Parallel executions overlap. This table counts "
            "each run once and includes repeated analyses of the same data. Additional example runs, "
            "recovery tests and standalone timing measurements are separate. With a single chain "
            "R-hat is unavailable. Status and warnings are recorded separately.",
            "",
            "## Repeated Python runs",
            "",
            "All six saved arrays match exactly across the original quick examples, the Numba grid "
            "checks and the final examples. The following links open individual short run reports "
            "with trace and distribution plots. Use the scientific report for longer fits.",
            "",
        ]
    )
    for key, ids in checks["runs"].items():
        reports = " · ".join(
            f"[{label}](../../runs/{value}/report.md)" for label, value in ids.items()
        )
        lines.append(f"- {key} · {reports}")
    lines.extend(["", "[Run IDs and report checksums](evidence.json)", ""])
    write_json(out / "evidence.json", dict(replays=checks, costs=totals, reports=links))
    write_text(out / "report.md", "\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
