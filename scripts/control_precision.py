"""Audit the control complement using the original and stable Octave replay captures."""

import math
import shutil
from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from check_store import check
from replay_reference import from_capture, terminal
from scipy.io import loadmat
from study_ledger import read_studies

from cdp.effects.estimators import contrasts
from cdp.effects.integration import conditional_means
from cdp.experiments.storage import (
    read_json,
    sha256,
    storage_root,
    unique_id,
    write_json,
    write_text,
)

PI = Decimal("3.1415926535897932384626433832795028841971693993751058209749446")


def decimal_control(capture, index, payload):
    """Direct summation for the recorded Gaussian data with nu0=2 and c0=1/2."""
    check(payload["binary"] == 0, "This calculation is specific to a continuous outcome")
    check(
        [payload[k] for k in ("a0", "b0", "mu0", "nu0", "tau0", "c0")] == [1, 1, 0, 2, 1, 0.5],
        "Prior",
    )
    with localcontext() as ctx:
        ctx.prec = 50
        d = Decimal.from_float
        p = payload["p1"]
        x = [d(float(t)) for t in capture["X_mc"][index]]
        z = capture["z_mc"].astype(int) - 1
        roots, children, leaves = (
            capture[name].reshape(z.max(axis=0)[:level] + 1)
            for level, name in enumerate(("Njs_mc", "Nljs_mc", "Nhljs_mc"), 1)
        )
        a, b, c = [d(float(v)) for v in payload["alpha"]]

        def dot(coeff, outcome=False):
            # Treatment is fixed at zero, skip the corresponding regression coefficient.
            slopes = coeff[2 if outcome else 1 :]
            return d(float(coeff[0])) + sum(t * d(float(v)) for t, v in zip(x, slopes, strict=True))

        def leaf(j, ell, h):
            density = Decimal(1)
            for value, prob in zip(x[:p], capture["x_pi_param_mat"][j, ell, h], strict=True):
                probability = d(float(prob))
                density *= (probability if value else 1 - probability) + Decimal(2) ** -52
            for value, mean, var in zip(
                x[p:],
                capture["x_mean_param_mat"][j, ell, h],
                capture["x_var_param_mat"][j, ell, h],
                strict=True,
            ):
                residual = value - d(float(mean))
                variance = d(float(var))
                density *= (-(residual**2) / (2 * variance)).exp() / (2 * PI * variance).sqrt()
            return density

        # The prior for a standardised continuous covariate is sqrt(3) times a t_2.
        base_x = Decimal(1) / 2**p
        for value in x[p:]:
            q = 6 + value**2
            base_x *= 3 / (q * q.sqrt())
        base_t = sum(1 / (1 + dot(v).exp()) for v in payload["prior_gamma"]) / len(
            payload["prior_gamma"]
        )
        base_y = sum(dot(v, True) for v in payload["prior_beta"]) / len(payload["prior_beta"])
        weights = [a * base_x * base_t]
        means = [base_y]
        records = []
        for j in np.flatnonzero(roots):
            nj = int(roots[j])
            y = dot(capture["beta_coeff_mc"][j], True)
            # Common 1/(M+a) cancels in the final ratio.
            weights.append(nj / (nj + b) * b * base_x * base_t)
            means.append(y)
            for ell in np.flatnonzero(children[j]):
                nl = int(children[j, ell])
                density = c / (nl + c) * base_x
                for h in np.flatnonzero(leaves[j, ell]):
                    density += int(leaves[j, ell, h]) * (nl + c) * leaf(j, ell, h)
                eta = dot(capture["gamma_coeff_mat"][j, ell])
                p0 = 1 / (1 + eta.exp())
                weights.append(nj / (nj + b) * nl * density * p0)
                means.append(y)
                rounded = 1 - 1 / (1 + math.exp(-float(eta))) if eta > -700 else 1.0
                records.append(
                    dict(
                        root=int(j) + 1,
                        child=int(ell) + 1,
                        logit=float(eta),
                        exact=str(p0),
                        subtraction=rounded,
                        relative_error=float(abs(d(rounded) / p0 - 1)),
                        position=len(weights) - 1,
                    )
                )
        denominator = sum(weights)
        exact = sum(w * y for w, y in zip(weights, means, strict=True)) / denominator
        for row in records:
            row["mass"] = float(weights[row.pop("position")] / denominator)
        return dict(
            value=str(exact),
            components=records,
            lost_mass=sum(r["mass"] for r in records if r["subtraction"] == 0),
            distorted_mass=sum(r["mass"] for r in records if r["relative_error"] > 0.01),
        )


def load_outputs(directory, record):
    work = directory / record["run_id"]
    for key, digest in record["sha256"].items():
        check(sha256(work / (key + ".mat")) == digest, f"Changed {key} for {work.name}")
    return [loadmat(work / (key + ".mat")) for key in ("counts", "capture", "result")]


def predictions(capture):
    return np.column_stack([capture[f"numt{t}_mc"] / capture[f"denomt{t}_mc"] for t in (0, 1)])


def compare(home, old_dir, new_dir, old, new):
    run = old["run_id"]
    for k in ("run_id", "checkpoint", "seed", "version", "ll_recorded", "ll_reference"):
        check(old[k] == new[k], f"Different {k}")
    sizes, start, r0 = load_outputs(old_dir, old)
    end_sizes, end, r1 = load_outputs(new_dir, new)
    for inputs, outputs, keys in [
        (sizes, end_sizes, ["njs", "nljs", "nhljs"]),
        (
            start,
            end,
            sorted(
                k for k in start if not k.startswith("__") and k not in ("numt0_mc", "denomt0_mc")
            ),
        ),
    ]:
        for key in keys:
            a, b = inputs[key], outputs[key]
            check(
                a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                f"Mismatch in {key}",
            )
    fit, state, draws, inputs, _ = terminal(home, run, old["seed"])
    cfg = replace(fit.config, policy="matlab")
    y = conditional_means(start["X_mc"], from_capture(start, state.alpha, True), draws, cfg)
    pred = np.exp(y) if cfg.binary else y
    effects = contrasts(y, cfg.binary)[2:]

    def check_values(capture, result):
        expected = predictions(capture)
        target = np.r_[result["rd"].ravel(), result["rr"].ravel()]
        errors = np.abs(pred - expected)
        mismatches = ~np.isclose(pred, expected, atol=1e-9, rtol=1e-8)
        return dict(
            failures=mismatches.sum(axis=0).tolist(),
            max_error=float(errors.max()),
            effect_errors=np.abs(effects - target).tolist(),
            n_effect_errors=int((~np.isclose(effects, target, atol=1e-9, rtol=1e-8)).sum()),
        )

    first = check_values(start, r0)
    second = check_values(end, r1)
    for comparison, record in [(first, old), (second, new)]:
        failed = sum(comparison["failures"]) + comparison["n_effect_errors"] > 0
        check(failed == ("error" in record), f"Disagreement with recorded outcome for {run}")
    i, t = np.unravel_index(np.argmax(np.abs(predictions(start) - pred)), pred.shape)
    return dict(
        run=run,
        scenario=old["scenario"],
        replicate=old["replicate"],
        policy=old["policy"],
        original=first,
        stable=second,
        index=int(i),
        t=int(t),
        python=float(pred[i, t]),
        before=float(predictions(start)[i, t]),
        after=float(predictions(end)[i, t]),
        change={k: float((r1[k] - r0[k]).item()) for k in ("rd", "rr") if r0[k].size},
    )


def main():
    home = storage_root()
    refs = read_studies()
    store = home / "comparisons"
    dirs = [store / refs[k] for k in ("octave_replay", "octave_control")]
    old, new = [read_json(d / "measurements.json") for d in dirs]
    m0, m1 = [read_json(d / "manifest.json") for d in dirs]
    for key in ("states", "source", "executable_sha256", "export", "engine"):
        check(m0[key] == m1[key], key)
    check(len(old) == len(new) == 58, "missing state")
    rows = [compare(home, *dirs, a, b) for a, b in zip(old, new, strict=True)]
    worst = max(rows, key=lambda r: r["original"]["max_error"])
    check(worst["t"] == 0, "expected a control discrepancy")
    details = old[rows.index(worst)]
    _, capture, _ = load_outputs(dirs[0], details)
    _, _, _, payload, _ = terminal(home, worst["run"], details["seed"])
    oracle = decimal_control(capture, worst["index"], payload)
    stats = {}
    for key in ("original", "stable"):
        group = [r[key] for r in rows]
        stats[key] = dict(
            prediction_errors=np.sum([r["failures"] for r in group], axis=0).tolist(),
            max_prediction_error=max(r["max_error"] for r in group),
            contrast_errors=sum(r["n_effect_errors"] for r in group),
            max_contrast_error=max(max(r["effect_errors"]) for r in group),
        )
    output = store / unique_id("control-precision")
    output.mkdir()
    shutil.copyfile(__file__, output / Path(__file__).name)
    write_json(
        output / "verification.json",
        dict(
            replays=[d.name for d in dirs],
            states=rows,
            summary=stats,
            largest=worst,
            decimal=oracle,
        ),
    )
    print(output, stats, flush=True)
    header = [
        "# Control probability sensitivity",
        "",
        "Every replay used identical simulated labels, parameters, counts, covariates and treated numerators and denominators.",
        "",
        "| Calculation | Control discrepancies | Treated discrepancies | Largest prediction error | Effect discrepancies | Largest effect error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, s in stats.items():
        n0, n1 = s["prediction_errors"]
        header.append(
            f"| {key} | {n0} | {n1} | {s['max_prediction_error']:.8g} | {s['contrast_errors']} | {s['max_contrast_error']:.8g} |"
        )
    header.extend(
        [
            "",
            f"The largest discrepancy was at predictive row {worst['index'] + 1} (one-based) of [{worst['run']}](../../runs/{worst['run']}/report.md). "
            f"Octave with subtraction gave {worst['before']:.12g}. Octave with the negative logit gave {worst['after']:.12g}. "
            f"Python gave {worst['python']:.12g}. An independent direct sum at 50 decimal digits gave {oracle['value']}.",
            "",
            f"Subtraction rounded to zero on components carrying {oracle['lost_mass']:.6%} of the accurately normalized control mass at this row. "
            f"Components with relative errors greater than 1% carried {oracle['distorted_mass']:.6%}.",
            "",
            "[Details](verification.json) · "
            + " · ".join(f"[{d.name}](../{d.name}/report.md)" for d in dirs),
            "",
        ]
    )
    write_text(output / "report.md", "\n".join(header))
    np.testing.assert_allclose(worst["python"], float(oracle["value"]), atol=1e-9, rtol=1e-8)
    check(
        stats["stable"]["prediction_errors"] == [0, 0] and stats["stable"]["contrast_errors"] == 0,
        "unresolved discrepancies",
    )


if __name__ == "__main__":
    main()
