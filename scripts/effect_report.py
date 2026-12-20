"""Build a portable local view of the registered cohorts and matched CDP effects."""

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np
from study_ledger import read_studies
from validation_report import TITLES, effect_label, flagged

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

TEMPLATE = Path(__file__).with_suffix(".html")


def pack_run(home, row):
    """Include only saved effect draws, metrics and links. Never embed individual records."""
    key = row["run_id"]
    if not re.fullmatch(r"run-[\w-]+", key) or row["status"] != "completed":
        raise ValueError(f"Invalid or incomplete run {key}")
    folder = home / "runs" / key
    result = FitResult.load(folder)
    if result.info["run_id"] != key or row["policy"] != result.config.policy:
        raise ValueError(f"Posterior identity mismatch for {key}")
    effects = {}
    for name, estimate in row["scoring"]["estimates"].items():
        metric = row["metrics"][name]
        samples = result.samples[name].astype("<f8", copy=False)
        if estimate["level"] != 0.95 or estimate["median"] != np.median(samples):
            raise ValueError(f"Wrong median or interval level for {key}")
        if any(estimate[k] != metric[k] for k in estimate if k != "covered"):
            raise ValueError(f"Disagreement between scoring and metrics for {key}")
        effects[name] = dict(
            code=effect_label(row["scenario"], name),
            **metric,
            covered=estimate["covered"],
            flag=flagged(metric),
            # C order and explicit byte order preserve every sampled value exactly.
            values=base64.b64encode(samples.tobytes()).decode("ascii"),
        )
    schedule = result.config.effect_iterations
    return dict(
        id=key,
        policy=row["policy"],
        replicate=row["replicate"],
        seconds=row["runtime_seconds"],
        warnings=len(row["warnings"]),
        missing=result.info["preprocessing"]["n_missing"],
        figure=(folder / "figures/diagnostics.png").is_file(),
        chains=result.config.n_chains,
        first=schedule[0],
        last=schedule[-1],
        samples=len(schedule),
        effects=effects,
    )


def cohorts(home, store, key, mode, *, sim7=False):
    if not re.fullmatch(r"[\w-]+", key):
        raise ValueError(f"Invalid comparison ID {key}")
    source = store / key
    multi = mode == "chains"
    groups = read_json(source / "groups.json")
    if multi:
        groups = groups["thesis" if sim7 else "pooled"]
        index = read_json(source / "index.json")
        labels = ("thesis",) if sim7 else ("extended", "panel")
        batches = [b for label in labels for b in index[label].values()]
    else:
        plans = read_json(source / "evidence.json")["batches"]
        # The thesis report also quotes the binary launcher cohorts. Those
        # fit IDs already occur in the full grid and must be counted only once.
        if sim7:
            groups = [g for g in groups if g["scenario"] == "thesis_sim7"]
            plans = {k: v for k, v in plans.items() if k.startswith("thesis_sim7_")}
        batches = list(plans.values())
    rows = []
    for batch in batches:
        rows.extend(read_json(store / batch / "summary.json")["runs"])
    if len({r["run_id"] for r in rows}) != len(rows) or aggregate(rows) != groups:
        raise ValueError(f"Duplicate IDs or disagreement with archived groups in {key}")
    panels = []
    for scenario in TITLES:
        for size in sorted({r["n"] for r in rows if r["scenario"] == scenario}):
            select = [r for r in rows if r["scenario"] == scenario and r["n"] == size]
            methods = {
                g["policy"]: g for g in groups if g["scenario"] == scenario and g["n"] == size
            }
            expected = {"validated"} if multi else {"validated", "matlab"}
            if methods.keys() != expected:
                raise ValueError(f"Unexpected policies in {key}")
            cases = {}
            for row in select:
                run = pack_run(home, row)
                if (run["chains"], run["samples"]) != ((4, 900) if multi else (1, 81)):
                    raise ValueError(f"Unexpected draw schedule for {run['id']}")
                pair = cases.setdefault(run["replicate"], {})
                if run["policy"] in pair:
                    raise ValueError(f"Duplicate replicate in {key}")
                pair[run["policy"]] = run
            if any(pair.keys() != expected for pair in cases.values()):
                raise ValueError(f"Missing replicate in {key}")
            panels.append(
                dict(
                    mode=mode,
                    source=key,
                    scenario=scenario,
                    name=TITLES[scenario],
                    n=size,
                    cases=cases,
                    methods=methods,
                )
            )
    if sum(len(p["cases"]) * len(p["methods"]) for p in panels) != len(rows):
        raise ValueError(f"Unrecognized workflow in {key}")
    return panels


def build(home, ledger, *, launchers=False):
    store = home / "comparisons"
    paired = ledger["policy_comparison" if launchers else "full_grid"]
    panels = cohorts(home, store, ledger["validation"], "chains")
    panels += cohorts(home, store, paired, "paired")
    if not launchers:
        panels += cohorts(home, store, ledger["validation"], "chains", sim7=True)
        panels += cohorts(home, store, ledger["thesis_tables"], "paired", sim7=True)
    ids = [run["id"] for p in panels for case in p["cases"].values() for run in case.values()]
    if len(ids) != len(set(ids)):
        raise ValueError("A fit was included more than once")
    payload = json.dumps(panels, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = TEMPLATE.read_text(encoding="utf-8")
    if html.count("DATA_GOES_HERE") != 1:
        raise ValueError("Missing or ambiguous report data section")
    output = store / unique_id("effects")
    path = output / "index.html"
    write_text(path, html.replace("DATA_GOES_HERE", payload))
    write_json(
        output / "manifest.json",
        dict(
            data_sources=list(dict.fromkeys(p["source"] for p in panels)),
            run_count=len(ids),
            html_sha256=sha256(path),
            template_sha256=sha256(TEMPLATE),
            generator_sha256=sha256(Path(__file__)),
        ),
    )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--launchers", action="store_true", help="Limit paired view to launcher sizes"
    )
    args = parser.parse_args()
    print(build(storage_root(), read_studies(), launchers=args.launchers))


if __name__ == "__main__":
    main()
