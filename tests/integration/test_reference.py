"""Offline integration against the actual reference. Input is read only."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import zscore

from cdp import CausalDirichletMixture
from cdp.cli import main
from cdp.experiments.datasets import COMMIT, reference_record, scenario1_mask
from cdp.experiments.storage import read_json

pytestmark = pytest.mark.reference


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    home = os.getenv("CDP_HOME")
    if not home:
        pytest.skip("Set CDP_HOME with a prepared reference to enable offline reference tests")
    source = Path(home) / "references" / "matlab" / COMMIT
    if not source.is_dir():
        pytest.skip("The pinned MATLAB checkout is unavailable")
    temp = tmp_path_factory.mktemp("reference")
    args = ["--root", str(temp), "prepare-data", "--reference", str(source)]
    assert main(args) == 0
    first = (temp / "datasets/original/manifest.json").read_bytes()
    assert main(args) == 0
    assert (temp / "datasets/original/manifest.json").read_bytes() == first
    return source, temp


def test_originals_and_typed_inputs(prepared):
    source, home = prepared
    base = home / "datasets"
    catalog = read_json(base / "original/manifest.json")
    assert catalog["commit"] == COMMIT
    assert len(catalog["attributes_sha256"]) == 7
    records = catalog["datasets"]
    assert len(records) == 70
    assert [k for k, v in records.items() if not v["valid"]] == ["scen3_n1000_run_ID4"]
    for name, meta in records.items():
        path = base / meta["original"]
        raw = (source / "datasets" / meta["scenario"] / f"{name}.txt").read_bytes()
        assert path.read_bytes() == raw
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
        if not meta["valid"]:
            assert (
                meta["sha256"] == "bed5182a560d93dcb39ab7b3348edf2438c5acecea5e9a18f78db4fe1675a993"
            )
            assert [len(row.split(b",")) for row in raw.splitlines()] == [86] * 256 + [82]
            assert "input" not in meta and not (base / "processed" / f"{name}.npz").exists()
            continue
        p, b = (4, 2) if name.startswith("scen1") else (84, 40)
        assert meta["binary_covariates"] == list(range(b))
        assert meta["continuous_covariates"] == list(range(b, p))
        with np.load(base / meta["input"], allow_pickle=False) as arrays:
            assert set(arrays.files) == {"X", "treatment", "outcome"}
            assert arrays["X"].shape == (meta["n"], p)
            values = np.column_stack([arrays["treatment"], arrays["X"], arrays["outcome"]])
            np.testing.assert_array_equal(values, np.loadtxt(path, delimiter=","))


def expected_mask(values, seed):
    # Evaluate the four printed logits independently in the original column order.
    t, b1, b2, x3, _, y = values.T
    logits = np.stack((b2 + y - 2, zscore(x3, ddof=1) + t - 2, y - t - 1.5, -b1 - b2 - 0.9), axis=1)
    probabilities = 1 / (1 + np.exp(-logits))
    return np.random.default_rng(seed).uniform(size=probabilities.shape) < probabilities


@pytest.mark.parametrize(
    "workflow, size, policy",
    [
        ("scenario1", 50, "validated"),
        ("scenario1_mar", 100, "validated"),
        ("scenario1_mar", 100, "matlab"),
        ("scenario3", 250, "validated"),
    ],
)
def test_reference_cli_and_api(prepared, workflow, size, policy, capsys):
    _, home = prepared
    path = home / f"{workflow}-{policy}.yaml"
    path.write_text(
        yaml.safe_dump(
            dict(
                scenario=workflow,
                sizes=[size],
                replicates=[1],
                storage="minimal",
                seed=42,
                checkpoint_interval=4,
                model=dict(
                    n_iterations=8, burn_in=2, n_prior_draws=20, n_predictive=16, policy=policy
                ),
            )
        )
    )
    capsys.readouterr()
    assert main(["--root", str(home), "run", "--config", str(path)]) == 0
    key = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("run-"))
    folder = home / "runs" / key
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    persisted = CausalDirichletMixture.load(folder).result_
    meta = reference_record(home, "scen3" if workflow == "scenario3" else "scen1", size, 1)
    values = np.loadtxt(home / "datasets" / meta["original"], delimiter=",")
    inputs = dict(X=values[:, 1:-1].copy(), treatment=values[:, 0], outcome=values[:, -1])
    if workflow.endswith("_mar"):
        mask = expected_mask(values, cfg["mask_seed"])
        np.testing.assert_array_equal(
            mask, scenario1_mask(inputs, np.random.default_rng(cfg["mask_seed"]))
        )
        info = read_json(folder / "results/input.json")
        assert info["missingness"]["count"] == mask.sum() == 70
        assert info["missingness"]["complete_initialization"] == (policy == "matlab")
        assert info["missingness"]["mask_sha256"] == hashlib.sha256(mask.tobytes()).hexdigest()
        if policy == "matlab":
            np.testing.assert_allclose(
                info["preprocessing"]["center"][2:], values[:, 3:5].mean(axis=0)
            )
            return
        inputs["X"][mask] = np.nan
    independent = (
        CausalDirichletMixture(**cfg["model"])
        .fit(**inputs, binary_covariates=meta["binary_covariates"])
        .result_
    )
    for field in ("effects", "trace", "acceptance", "imputation_mean", "imputation_last"):
        np.testing.assert_array_equal(getattr(persisted, field), getattr(independent, field))
