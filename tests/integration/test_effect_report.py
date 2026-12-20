"""Lossless embedding and source validation for the local study report."""

import base64
from pathlib import Path

import numpy as np
import pytest

from cdp.experiments.configuration import Experiment
from cdp.experiments.runner import run_experiment
from cdp.experiments.storage import read_json
from cdp.results import FitResult

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def test_study_ledger_override(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from study_ledger import read_studies

    ledger = tmp_path / "custom.yaml"
    monkeypatch.setenv("CDP_EVIDENCE", str(ledger))
    ledger.write_text("extended: batch-123\n")
    assert read_studies() == {"extended": "batch-123"}
    ledger.write_text("- wrong\n")
    with pytest.raises(ValueError, match="mapping"):
        read_studies()


@pytest.mark.parametrize("scenario", ["synthetic_mar", "synthetic_continuous"])
def test_embedded_draws_match_posterior(tmp_path, cfg, monkeypatch, scenario):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from effect_report import TEMPLATE, pack_run

    assert TEMPLATE.read_text().count("DATA_GOES_HERE") == 1
    model = cfg.to_dict()
    model.pop("random_state")
    model.pop("outcome_type")
    model.update(n_chains=2, effect_interval=2)
    batch = run_experiment(Experiment(scenario, [24], [1], model, storage="minimal"), tmp_path)
    row = read_json(batch / "summary.json")["runs"][0]
    fit = FitResult.load(tmp_path / "runs" / row["run_id"])
    run = pack_run(tmp_path, row)
    assert (run["chains"], run["samples"], run["first"], run["last"]) == (2, 4, 6, 12)
    assert run["figure"] is False
    assert (run["missing"] > 0) == (scenario == "synthetic_mar")
    assert set(run["effects"]) == set(row["scoring"]["targets"])
    for name, data in run["effects"].items():
        values = np.frombuffer(base64.b64decode(data["values"]), dtype="<f8").reshape(2, 4)
        np.testing.assert_array_equal(values, fit.samples[name])
        assert np.median(values) == data["median"]
    row["scoring"]["estimates"]["ate"]["median"] += 1.0
    with pytest.raises(ValueError, match="Wrong median"):
        pack_run(tmp_path, row)


def test_error_metrics_distinguish_cancellation(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from thesis_tables import compare_errors

    metrics = dict(target=2.0, bias=0.0, rmse=1.0, empirical_sd=np.sqrt(2.0))
    values = compare_errors([1, 3], metrics)
    assert values["mae"] == 1.0
    assert values["absolute_bias"] == 0.0
    with pytest.raises(AssertionError):
        compare_errors([1, 3], {**metrics, "empirical_sd": 1.0})
