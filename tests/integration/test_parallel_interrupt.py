"""Stop only our own CLI parent and verify that workers leave recoverable runs."""

import subprocess
import sys
import time

import numpy as np
import yaml

from cdp import CausalDirichletMixture
from cdp.experiments.runner import resume_run
from cdp.experiments.simulation import simulate
from cdp.experiments.storage import read_json


def test_stop_pool_and_resume(tmp_path):
    config = dict(
        scenario="synthetic_continuous",
        sizes=[40],
        replicates=[1, 2, 3, 4],
        jobs=2,
        checkpoint_interval=10,
        storage="minimal",
        model=dict(
            n_iterations=140,
            burn_in=10,
            n_chains=1,
            effect_interval=10,
            n_prior_draws=20,
            n_predictive=16,
            parent_move_interval=5,
        ),
    )
    path = tmp_path / "pool.yaml"
    path.write_text(yaml.safe_dump(config))
    cmd = [sys.executable, "-m", "cdp.cli", "--root", str(tmp_path), "run", "--config", str(path)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
        try:
            until = time.monotonic() + 60
            while child.poll() is None and time.monotonic() < until:
                paths = sorted((tmp_path / "runs").glob("*/status.json"))
                active = [read_json(p) for p in paths]
                if any(s["iterations"][0] >= 10 for s in active):
                    child.terminate()
                    break
                time.sleep(0.01)
            stdout, stderr = child.communicate(timeout=60)
        finally:
            if child.poll() is None:
                child.kill()
    assert child.returncode == 130, (stdout, stderr)
    (batch,) = (tmp_path / "comparisons").glob("batch-*")
    ledger = read_json(batch / "summary.json")["runs"]
    statuses = [r["status"] for r in ledger]
    print("After SIGTERM on the pool parent", statuses)
    assert len(statuses) == 4
    assert "interrupted" in statuses and "queued" in statuses
    assert set(statuses) <= {"interrupted", "queued"}
    # Both previously queued and partially sampled runs must remain usable.
    for status in ("interrupted", "queued"):
        key = next(row["run_id"] for row in ledger if row["status"] == status)
        folder = tmp_path / "runs" / key
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        result = resume_run(tmp_path, key)
        assert result["status"] == "completed", result
        restored = CausalDirichletMixture.load(folder).result_
        x = simulate(cfg["n"], cfg["data_seed"], "continuous")
        control = CausalDirichletMixture(**cfg["model"]).fit(**x, binary_covariates=[0]).result_
        np.testing.assert_array_equal(restored.trace, control.trace)
        np.testing.assert_array_equal(restored.effects, control.effects)
    assert read_json(batch / "summary.json")["groups"][0]["completed"] == 2
    before = {p: read_json(p) for p in paths}
    command = [sys.executable, "-m", "cdp.cli", "--root", str(tmp_path), "resume", batch.name]
    subprocess.run(command, check=True, timeout=60)
    assert read_json(batch / "summary.json")["groups"][0]["completed"] == 4
    for path, old in before.items():
        new = read_json(path)
        assert new["status"] == "completed"
        if old["status"] == "completed":
            assert new == old
        else:
            assert new["attempts"] == old["attempts"] + 1
    assert sorted((tmp_path / "runs").glob("*/status.json")) == paths
