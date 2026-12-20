"""Verify and summarize the two strict and one adapted Octave comparisons."""

import hashlib
import os
from pathlib import Path

from check_reference_runtime import assess, verify_reference
from study_ledger import read_studies

from cdp.experiments.datasets import COMMIT
from cdp.experiments.storage import (
    read_json,
    sha256,
    storage_root,
    unique_id,
    write_json,
    write_text,
)


def main():
    ledger = read_studies()
    home = storage_root()
    root = home / "comparisons"
    reference = (home / "references/matlab" / COMMIT).resolve(strict=True)
    digest = verify_reference(reference)
    folders = [root / ledger[key] for key in ("octave_initial", "octave_strict", "octave_column")]
    raw = [read_json(f / "observed.json") for f in folders]
    metadata = [read_json(f / "manifest.json") for f in folders]
    results = [read_json(f / "checks.json") for f in folders]
    hashes = {}
    for i, (folder, meta, data, result) in enumerate(
        zip(folders, metadata, raw, results, strict=True)
    ):
        if (
            meta["engine"] != "octave"
            or meta["source_commit"] != COMMIT
            or not meta["unchanged"]
            or meta["source"] != digest
            or len(digest) != 59
            or meta["executable_sha256"] != metadata[0]["executable_sha256"]
            or meta["fixture_sha256"] != sha256(folder / "reference_fixtures.m")
            or meta["exit_code"] != 0
        ):
            raise ValueError(f"Interpreter or reference mismatch in {folder}")
        files = (
            "manifest.json",
            "checks.json",
            "observed.json",
            "runtime.log",
            "reference_fixtures.m",
            "check_reference_runtime.py",
        )
        hashes[folder.name] = {name: sha256(folder / name) for name in files}
        checks = result["checks"]
        rejected = {c["name"] for c in checks if not c["passed"]}
        blocked = {"source_rr", "source_rd", "source_ate"} if i < 2 else set()
        if len(checks) != 23 or rejected != blocked or result != assess(data):
            raise ValueError(f"Fixture checks changed in {folder}")
        # The initial attempt predates the adapter. Verify all function paths below.
        changes = meta.get("compatibility_edits", {}) if i == 0 else meta["compatibility_edits"]
        modified = {"compute_effect_binary", "compute_effect_continuous"} if i == 2 else set()
        if set(changes) != modified or len(data["functions"]) != 10:
            raise ValueError(f"Unexpected compatibility changes in {folder}")
        for name, location in data["functions"].items():
            if name not in changes:
                rel = Path(location).resolve(strict=True).relative_to(reference).as_posix()
                if rel not in digest or Path(location).stem != name:
                    raise ValueError(f"Unexpected path for {name}")
                continue
            info = changes[name]
            before = (reference / "effect" / f"{name}.m").read_bytes()
            after = before.replace(b"Njs_mc = zeros(k_mc,0);", b"Njs_mc = zeros(k_mc,1);")
            if (
                info["path"] != location
                or hashlib.sha256(before).hexdigest() != info["source_sha256"]
                or before == after
                or hashlib.sha256(after).hexdigest() != info["temporary_sha256"]
            ):
                raise ValueError(f"Preallocation differs for {name}")
    # Compare every other number, including all stochastic summaries, without tolerance.
    keys = sorted(raw[0].keys() - {"errors", "functions"})
    if any(row[k] != raw[0][k] for row in raw[1:] for k in keys):
        raise ValueError("Strict and preallocated results differ outside effect functions")
    if raw[-1]["errors"] or any(
        not {"binary", "continuous"}.issubset(row["errors"]) for row in raw[:2]
    ):
        raise ValueError("Unexpected reference errors")
    output = root / unique_id("runtime")
    archives = Path(os.environ["CDP_CACHE"]) / "octave-debs"
    checksums = (archives / "SHA256SUMS").read_text()
    for entry in checksums.splitlines():
        expected, name = entry.split()
        if sha256(archives / name) != expected:
            raise ValueError(f"Interpreter archive changed in cache at {name}")
    write_text(output / "SHA256SUMS", checksums)
    write_json(
        output / "verification.json",
        dict(sources=hashes, exact_match=keys, archive_count=len(checksums.splitlines())),
    )
    lines = [
        "# Executable source checks",
        "",
        "The independent interpreter ran ten selected functions. MATLAB execution is unverified.",
        "Full checks include hand calculations and Python results. The strict interpreter "
        "could not evaluate the two effect functions, affecting three estimates. In separate "
        "temporary copies one column of counts was allocated explicitly. All other measured "
        "results matched exactly across the three attempts. All 59 original source files "
        "remained unchanged.",
        "",
        "| GNU Octave | Version | Passed | Seconds | Evidence |",
        "|---|---|---:|---:|---|",
    ]
    for label, folder, data, meta, result in zip(
        ("Strict", "Strict repeat", "One column"), folders, raw, metadata, results, strict=True
    ):
        passed = sum(c["passed"] for c in result["checks"])
        lines.append(
            f"| {label} | {data['version']} | {passed}/23 | {meta['seconds']:.2f} | "
            f"[Results](../{folder.name}/checks.json) · [Raw](../{folder.name}/observed.json) · "
            f"[Manifest](../{folder.name}/manifest.json) |"
        )
    final = results[-1]
    values = {c["name"]: c["observed"] for c in final["checks"]}
    lines.extend(
        [
            "",
            f"The interpreter replay drew counts {raw[-1]['counts']} for the two occupied paths "
            "and the new path. Only the last row uses the fitted counts (3, 2).",
            "",
            "| Calculation | Risk difference | Relative risk | Continuous ATE |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, pattern in [
        ("Octave with explicit allocation", "source_{}"),
        ("Python, cubic counts", "python_{}_power_3"),
        ("Python, linear counts", "python_{}_power_1"),
        ("Linear with fitted counts", None),
    ]:
        row = [
            values[pattern.format(k)] if pattern else final["linear_fitted"][k]
            for k in ("rd", "rr", "ate")
        ]
        lines.append(f"| {label} | " + " | ".join(f"{v:.10f}" for v in row) + " |")
    lines.extend(
        [
            "",
            "These are controlled calculations with common covariate densities. "
            "Only the first two rows implement the executable multiplication.",
            "",
            "[Evidence hashes and matching fields](verification.json) · "
            "[Ubuntu archive checksums](SHA256SUMS)",
            "",
        ]
    )
    write_text(output / "report.md", "\n".join(lines))
    print(output)


if __name__ == "__main__":
    main()
