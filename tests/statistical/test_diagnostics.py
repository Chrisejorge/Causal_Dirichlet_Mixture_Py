"""Diagnostic calibration independent of the CDP simulation, per validation_protocol.md."""

import numpy as np
import pytest

from cdp.diagnostics.convergence import convergence_warnings, diagnostics

pytestmark = pytest.mark.statistical


def ar1(rho):
    values = np.random.default_rng(72461).standard_normal((4, 12000))
    scale = np.sqrt(1 - rho**2)
    for t in range(1, values.shape[1]):
        values[:, t] = rho * values[:, t - 1] + scale * values[:, t]
    return values


@pytest.mark.parametrize("rho", [0.0, 0.8])
def test_ess_mcse_against_ar1_autocorrelation_sum(rho):
    draws = ar1(rho)
    expected_ess = draws.size * (1 - rho) / (1 + rho)
    expected_mcse = np.sqrt(1 / expected_ess)
    result = diagnostics(draws)
    print(f"AR(1) rho={rho} ESS {expected_ess:.3f}, MCSE {expected_mcse:.6g} vs {result}")
    assert abs(result["ess"] / expected_ess - 1) < 0.2
    assert abs(result["mcse"] / expected_mcse - 1) < 0.15
    assert result["rhat"] <= 1.01


def test_between_chain_shift_is_detected():
    draws = ar1(0.0)
    draws[-1] += 2
    result = diagnostics(draws)
    print(f"Shifted last chain {result}")
    assert result["rhat"] > 1.05
    messages = convergence_warnings({"shift": result})
    assert any("shift R-hat" in message and "exceeds" in message for message in messages)


@pytest.mark.parametrize("draws", [np.ones((4, 100)), np.arange(12).reshape(4, 3)])
def test_diagnostics_unavailable(draws):
    assert diagnostics(draws) == dict(ess=None, ess_tail=None, rhat=None, mcse=None)
