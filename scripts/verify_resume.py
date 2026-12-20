"""Interrupt our own CLI child at a known checkpoint and compare to a second complete fit."""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

from cdp import CausalDirichletMixture
from cdp.experiments.storage import read_json, storage_root, unique_id, write_json


def verify(abrupt=False, backend="numpy", new_leaf="prior"):
    home = storage_root()
    config = dict(
        scenario="scenario1_mar",
        sizes=[50],
        replicates=[2],
        storage="standard",
        checkpoint_interval=5,
        seed=303030,
        figures=False,
        model=dict(
            n_iterations=65,
            burn_in=15,
            n_chains=2,
            n_predictive=64,
            n_prior_draws=128,
            effect_interval=2,
            check_every=5,
            backend=backend,
            new_leaf=new_leaf,
        ),
    )
    with tempfile.TemporaryDirectory(dir=os.getenv("CDP_SCRATCH")) as tmp:
        path = Path(tmp) / "recovery.yaml"
        path.write_text(yaml.safe_dump(config))
        command = [sys.executable, "-m", "cdp.cli", "run", "--config", str(path)]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as child:
            run = next(line.strip() for line in child.stdout if line.startswith("run-"))
            folder = home / "runs" / run
            deadline = time.monotonic() + 90
            while child.poll() is None and time.monotonic() < deadline:
                status = read_json(folder / "status.json")
                if status["iterations"][1] >= 10:
                    if abrupt:
                        child.kill()
                    else:
                        child.terminate()
                    break
                time.sleep(0.01)
            child.communicate(timeout=90)
            assert child.returncode == (-signal.SIGKILL if abrupt else 130), child.returncode
        partial = json.loads(
            subprocess.check_output([sys.executable, "-m", "cdp.cli", "status", run], text=True)
        )
        assert partial["status"] == "interrupted" and partial["iterations"][1] < 65
        subprocess.run([sys.executable, "-m", "cdp.cli", "resume", run], check=True)
        message = subprocess.check_output(command, text=True)
        reference = next(line for line in message.splitlines() if line.startswith("run-"))
    resumed = CausalDirichletMixture.load(folder).result_
    direct = CausalDirichletMixture.load(home / "runs" / reference).result_
    checked = []
    for field in (
        "effects",
        "trace",
        "imputation_mean",
        "imputation_last",
        "acceptance",
        "missing_indices",
    ):
        np.testing.assert_array_equal(getattr(resumed, field), getattr(direct, field))
        checked.append(field)
    evidence = dict(
        interrupted_after=partial["iterations"],
        signal="SIGKILL" if abrupt else "SIGTERM",
        backend=backend,
        new_leaf=new_leaf,
        resumed=run,
        uninterrupted=reference,
        identical_arrays=checked,
        completed=read_json(folder / "status.json"),
    )
    output = home / "comparisons" / unique_id("recovery") / "verification.json"
    write_json(output, evidence)
    print(json.dumps(evidence, indent=2))
    print(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--abrupt", action="store_true", help="Simulate an uncatchable process stop")
    cli.add_argument("--backend", choices=("numpy", "numba"), default="numpy")
    cli.add_argument("--new-leaf", choices=("prior", "conditional"), default="prior")
    verify(**vars(cli.parse_args()))
