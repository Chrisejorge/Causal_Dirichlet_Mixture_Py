"""Pinned reference acquisition, immutable originals and separately scored simulations."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
from scipy.special import expit

from cdp.data.validation import require_binary

from .storage import (
    atomic_file,
    prepare_storage,
    preserve_json,
    read_json,
    read_npz,
    sha256,
    write_npz,
)

COMMIT = "bf375b7f8d2eeb2d262246a67f4f1b4fdc77d059"
REPO = "https://github.com/Chrisejorge/Causal_Dirichlet_Mixture.git"
SCENARIOS = {"scen1": ((50, 100, 250, 1000), 2, 2), "scen3": ((250, 1000, 3000), 40, 44)}
TARGETS = {"scen1": {"ate": 0.13, "relative_risk": 1.5}, "scen3": {"ate": 1.503}}


def _git(*args) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def reference_tree(home: Path, reference=None):
    directory = Path(reference) if reference else home / "references" / "matlab" / COMMIT
    if not directory.exists() and reference is None:
        _git("clone", "--no-checkout", REPO, str(directory))
        _git("-C", str(directory), "checkout", "--detach", COMMIT)
    if _git("-C", str(directory), "rev-parse", "HEAD") != COMMIT:
        raise ValueError(f"Reference must be checked out at {COMMIT}")
    files = _git("-C", str(directory), "ls-tree", "-r", COMMIT, "datasets")
    blobs = {row.split("\t")[1]: row.split()[2] for row in files.splitlines()}
    return directory, blobs


def preserve_file(source, blobs, target, name):
    key = f"datasets/{name}"
    raw = (source / key).read_bytes()
    git_id = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if git_id != blobs[key]:
        raise ValueError(f"{key} differs from the pinned Git blob")
    if target.exists():
        if target.read_bytes() != raw:
            raise ValueError(f"Refusing to overwrite a different preserved original {target}")
    else:
        with atomic_file(target) as f:
            f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def inspect_dataset(path, n, p_binary, p_continuous, binary_outcome):
    """Check every line, refusing truncation and surplus rows or columns."""
    columns = p_binary + p_continuous + 2
    rows = 0
    errors = []
    with path.open("rb") as f:
        for i, row in enumerate(f, 1):
            fields = row.count(b",") + 1
            if fields != columns:
                errors.append(f"row {i} has {fields} fields, expected {columns}")
            else:
                rows += 1
    if rows != n:
        errors.append(f"{rows} complete rows, expected {n}")
    record = {"complete_rows": rows, "columns": columns, "errors": errors, "valid": False}
    if errors:
        return record, None
    try:
        array = np.loadtxt(path, delimiter=",", ndmin=2)
        if array.shape != (n, columns) or not np.isfinite(array).all():
            raise ValueError("shape mismatch or non-finite values")
        require_binary(array[:, : 1 + p_binary], "T or binary X")
        if array[:, 0].min() == array[:, 0].max():
            raise ValueError("only one treatment level")
        if binary_outcome:
            require_binary(array[:, -1], "Y")
    except ValueError as error:
        errors.append(str(error))
        return record, None
    record["valid"] = True
    return record, dict(X=array[:, 1:-1], treatment=array[:, 0], outcome=array[:, -1])


def prepare_reference(root=None, reference=None):
    home = prepare_storage(root)
    source, blobs = reference_tree(home, reference)
    base = home / "datasets"
    catalog = {}
    attributes = {}
    for scen, (sizes, b, c) in SCENARIOS.items():
        for n in sizes:
            prefix = f"{scen}_n{n}"
            attr = f"{scen}/{prefix}_atrributes.txt"
            original = base / "original" / attr
            attributes[attr] = preserve_file(source, blobs, original, attr)
            if original.read_text().splitlines() != ["T,X,Y", "pt,1", f"p1,{b}", f"p2,{c}"]:
                raise ValueError(f"Unexpected schema in {attr}")
            for rep in range(1, 11):
                key = f"{prefix}_run_ID{rep}"
                name = f"{scen}/{key}.txt"
                file = base / "original" / name
                checksum = preserve_file(source, blobs, file, name)
                record, arrays = inspect_dataset(file, n, b, c, scen == "scen1")
                record.update(
                    dataset_id=key,
                    commit=COMMIT,
                    scenario=scen,
                    n=n,
                    replicate=rep,
                    original=f"original/{name}",
                    sha256=checksum,
                    attributes=attr,
                    binary_covariates=list(range(b)),
                    continuous_covariates=list(range(b, b + c)),
                    outcome_type="binary" if scen == "scen1" else "continuous",
                )
                if arrays is not None:
                    processed = base / "processed" / f"{key}.npz"
                    if processed.exists():
                        previous = read_npz(processed)
                        if previous.keys() != arrays.keys() or any(
                            not np.array_equal(v, previous[k]) for k, v in arrays.items()
                        ):
                            raise ValueError(f"Existing processed data changed for {key}")
                    else:
                        write_npz(processed, **arrays)
                    record.update(
                        input=str(processed.relative_to(base)), input_sha256=sha256(processed)
                    )
                catalog[key] = record
    preserve_json(
        base / "original" / "manifest.json",
        dict(
            commit=COMMIT,
            source=REPO,
            column_order="T, binary X, continuous X, Y",
            attributes_sha256=attributes,
            datasets=catalog,
        ),
    )
    preserve_json(base / "population_targets.json", TARGETS)
    return catalog


def load_inputs(base: Path, record: dict):
    if not record["valid"]:
        raise ValueError(f"Invalid dataset {record['dataset_id']}: " + ", ".join(record["errors"]))
    path = base / record["input"]
    if sha256(path) != record["input_sha256"]:
        raise ValueError(f"Input checksum mismatch for {path}")
    if "original" in record and sha256(base / record["original"]) != record["sha256"]:
        raise ValueError(f"Original checksum mismatch for {record['dataset_id']}")
    return read_npz(path)


def reference_record(home, scenario, n, replicate):
    key = f"{scenario}_n{n}_run_ID{replicate}"
    manifest = home / "datasets" / "original" / "manifest.json"
    if not manifest.exists():
        raise ValueError("No data catalog. Run cdp prepare-data first")
    catalog = read_json(manifest)
    if catalog["commit"] != COMMIT or key not in catalog["datasets"]:
        raise ValueError(f"Unknown pinned dataset {key}")
    return catalog["datasets"][key]


def scenario1_mask(inputs, rng):
    """Simulate the four deletion rules on complete data, outside the estimator."""
    x, t, y = inputs["X"], inputs["treatment"], inputs["outcome"]
    if x.shape[1] != 4 or not np.isfinite(x).all():
        raise ValueError("Scenario 1 deletion requires four complete input covariates")
    z = (x[:, 2] - x[:, 2].mean()) / (x[:, 2].std(ddof=1) or 1.0)
    logits = np.column_stack((-2 + x[:, 1] + y, -2 + z + t, -1.5 - t + y, -0.9 - x[:, 0] - x[:, 1]))
    return rng.random(logits.shape) < expit(logits)
