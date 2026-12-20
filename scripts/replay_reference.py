"""Replay both reference effects on all fixed, terminal launcher-size CDP states."""

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
import traceback
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from check_reference_runtime import interpreter, preallocate, verify_reference
from check_store import check
from scipy.io import loadmat, savemat
from study_ledger import read_studies

from cdp.clustering.assignment import path_table
from cdp.clustering.state import ClusterState
from cdp.config import ModelConfig
from cdp.distributions.priors import Priors
from cdp.effects.estimators import contrasts
from cdp.effects.integration import Mixture, PriorDraws, conditional_means
from cdp.experiments.checkpoint import _read
from cdp.experiments.datasets import COMMIT, load_inputs
from cdp.experiments.storage import (
    identity,
    read_json,
    sha256,
    storage_root,
    unique_id,
    write_json,
    write_text,
)
from cdp.inference.sampler import generator
from cdp.results import FitResult

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parent / "docs/reference_replay_protocol.md"
EXPORT = """
save(getenv('CDP_STATE_CAPTURE'),'z_mc','X_mc','Njs_mc','Nljs_mc','Nhljs_mc',...
     'beta_coeff_mc','gamma_coeff_mat','x_pi_param_mat','x_mean_param_mat','x_var_param_mat',...
     'numt1_mc','denomt1_mc','numt0_mc','denomt0_mc','-v7');
"""


def prepare_copies(reference, tmp, engine, stable_control=False):
    edits = preallocate(reference, tmp) if engine == "octave" else {}
    for kind in ("binary", "continuous"):
        name = f"compute_effect_{kind}"
        file = tmp / (name + ".m")
        source = reference / "effect" / file.name
        if engine == "matlab":
            shutil.copyfile(source, file)
            edits[name] = {"source_sha256": sha256(source)}
        if stable_control:
            before = b"tmpht0x = 1 - prob_t;"
            after = b"tmpht0x = expit(-(X_matrix_mc * tmpcoeff'));"
            data = file.read_bytes()
            check(data.count(before) == 1, f"Unexpected control formula in {name}")
            file.write_bytes(data.replace(before, after))
            edits[name].update(control_before=before.decode(), control_after=after.decode())
        # Neither function has a closing end. Export after the final returned value.
        with file.open("ab") as stream:
            stream.write(EXPORT.encode())
        edits[name]["export_sha256"] = sha256(file)
    return edits


def local_labels(z):
    """One-based sibling ranks, plus the Python slots in flattened MATLAB order."""
    local = np.empty_like(z)
    slots = []
    for depth in range(3):
        keys, inv = np.unique(z[:, : depth + 1], axis=0, return_inverse=True)
        parent = keys[:, :depth]
        change = np.r_[True, np.any(parent[1:] != parent[:-1], axis=1)]
        position = np.arange(len(keys))
        rank = 1 + position - np.maximum.accumulate(position * change)
        local[:, depth] = rank[inv]
        slots.append(keys[:, -1])
    return local, slots


def check_counts(z, evidence, names):
    """Allow Octave to omit trailing singleton dimensions, but no unassigned rows."""
    z = np.asarray(z, dtype=int) - 1
    for level, name in enumerate(names, 1):
        expected = np.zeros(z.max(axis=0)[:level] + 1, dtype=int)
        np.add.at(expected, tuple(z[:, :level].T), 1)
        np.testing.assert_array_equal(evidence[name].reshape(expected.shape), expected)


def terminal(home, run_id, seed):
    folder = home / "runs" / run_id
    fit = FitResult.load(folder)
    cfg, info = fit.config, fit.info
    manifest = read_json(folder / "manifest.json")
    settings = yaml.safe_load((folder / "config.yaml").read_text())
    check(
        identity(settings) == manifest["config_sha256"] and ModelConfig(**settings["model"]) == cfg,
        "changed config",
    )
    check(
        cfg.n_iterations == 10000
        and cfg.n_chains == 1
        and cfg.n_predictive == 1000
        and cfg.n_prior_draws == 10000,
        "budget",
    )
    [path] = (folder / "checkpoints/chain-000").glob("000000010000-*.npz")
    meta, cp = _read(path)
    sig = meta["signature"]
    prep = info["preprocessing"]
    check(
        sig["data"] == prep["checksum"]
        and sig["config"] == identity(settings["model"])
        and sig["run"] == identity(manifest),
        "signature",
    )
    state = ClusterState(*(cp[k] for k in ClusterState._fields))
    state.validate()
    np.testing.assert_array_equal(cp["trace"], fit.trace[0])
    np.testing.assert_array_equal(cp["effects"], fit.effects[0])
    np.testing.assert_array_equal(fit.trace[0, -1, 1:], np.r_[state.sizes, state.alpha])
    prior = Priors(np.array(info["prior_beta"]), np.array(info["prior_gamma"]))
    draws = PriorDraws.generate(generator(cfg.random_state, 0, 2), prior, cfg)
    check(
        sig["mc"] == hashlib.sha256(draws.gamma.tobytes() + draws.beta.tobytes()).hexdigest(),
        "prior draws",
    )
    inputs = load_inputs(home / "datasets", manifest["dataset"])
    x = inputs["X"].copy()
    row, col = fit.missing_indices.T
    x[row, col] = np.nan
    x = (x[:, prep["order"]] - prep["center"]) / prep["scale"]
    mask = np.isnan(x)
    x[mask] = cp["imputed"]
    back = x * prep["scale"] + prep["center"]
    np.testing.assert_array_equal(back[mask], fit.imputation_last[0])
    z, (j, ell, h) = local_labels(state.z)
    p1 = prep["p_binary"]
    payload = dict(
        X=x,
        T=inputs["treatment"][:, None],
        Y=inputs["outcome"][:, None],
        z=z,
        p1=p1,
        p2=x.shape[1] - p1,
        seed=seed,
        binary=int(cfg.binary),
        beta=state.beta[j],
        sigma2=state.sigma2[j, None],
        gamma=state.gamma[ell],
        prob=state.pi[h],
        mu=state.mean[h],
        variance=state.variance[h],
        alpha=state.alpha,
        beta0=prior.beta,
        vbeta=cfg.beta_variance,
        gamma0=prior.gamma,
        vgamma=cfg.gamma_variance,
        prior_beta=draws.beta,
        prior_gamma=draws.gamma,
        M=cfg.n_predictive,
        **{k: getattr(cfg, k) for k in ("a0", "b0", "nu0", "tau0", "c0", "mu0")},
    )
    return fit, state, draws, payload, path.name


def from_capture(capture, alpha, multiply):
    """Remap the occupied simulated paths, including any holes in the labels."""
    z = capture["z_mc"].astype(int) - 1
    j, ji, nj = np.unique(z[:, 0], return_inverse=True, return_counts=True)
    ell, ei, li, nl = np.unique(
        z[:, :2], axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    h, hi, nh = np.unique(z, axis=0, return_index=True, return_counts=True)
    table = path_table(nj, nl, nh, ji[ei], li[hi], alpha, multiply=multiply)
    return Mixture(
        table,
        capture["beta_coeff_mc"][j],
        capture["gamma_coeff_mat"][tuple(ell.T)],
        *(capture["x_" + key + "_param_mat"][tuple(h.T)] for key in ("pi", "mean", "var")),
    )


def compare_capture(fit, state, draws, capture, result):
    check_counts(capture["z_mc"], capture, ("Njs_mc", "Nljs_mc", "Nhljs_mc"))
    x = capture["X_mc"]
    cfg = replace(fit.config, policy="matlab")
    check(x.shape == (cfg.n_predictive, state.gamma.shape[1] - 1), "predictive shape")
    measured = np.column_stack([capture[f"numt{t}_mc"] / capture[f"denomt{t}_mc"] for t in (0, 1)])
    target = np.concatenate([result["rd"].ravel(), result["rr"].ravel()])
    check(
        np.isfinite(measured).all() and np.isfinite(target).all(), "non-finite reference prediction"
    )
    values = {}
    for label, mix in [
        ("multiply", from_capture(capture, state.alpha, True)),
        ("divide", from_capture(capture, state.alpha, False)),
        ("fitted", Mixture.fitted(state)),
    ]:
        # Hold epsilon, the prior integrals and the X sample fixed for all three calculations.
        pred = conditional_means(x, mix, draws, cfg)
        effect = contrasts(pred, cfg.binary)
        if label == "multiply":
            yi = np.exp(pred) if cfg.binary else pred
            error = float(np.max(np.abs(yi - measured)))
            diff = float(np.max(np.abs(effect[2:] - target)))
            np.testing.assert_allclose(yi, measured, atol=1e-9, rtol=1e-8)
            np.testing.assert_allclose(effect[2:], target, atol=1e-9, rtol=1e-8)
        values[label] = effect[2:].tolist()
    return dict(
        max_prediction_error=error, max_contrast_error=diff, reference=target.tolist(), **values
    )


def cases(home):
    folder = home / "comparisons"
    index = read_json(folder / read_studies()["launchers"] / "index.json")
    keys = set()
    for label, batch in sorted(index.items()):
        scenario, policy = label.rsplit("_", 1)
        rows = read_json(folder / batch / "summary.json")["runs"]
        for row in sorted(rows, key=lambda r: r["replicate"]):
            run_id = row["run_id"]
            check(row["status"] == "completed" and run_id not in keys, run_id)
            keys.add(run_id)
            yield dict(
                scenario=scenario,
                policy=policy,
                replicate=row["replicate"],
                n=row["n"],
                seed=20261220 + len(keys),
                run_id=run_id,
            )


def replay(home, out, scratch, env, command, record):
    work = out / record["run_id"]
    work.mkdir()
    fit, state, draws, payload, checkpoint = terminal(home, record["run_id"], record["seed"])
    check(fit.config.policy == record["policy"] and fit.info["run_id"] == work.name, "fit identity")
    record.update(checkpoint=checkpoint, fitted_sizes=state.sizes.tolist())
    temp = scratch / "input.mat"
    savemat(temp, {k: np.asarray(v, dtype=float) for k, v in payload.items()})
    files = {name: work / f"{name}.mat" for name in ("counts", "capture", "result")}
    local = {
        **env,
        "CDP_STATE_INPUT": str(temp),
        **{"CDP_STATE_" + k.upper(): str(v) for k, v in files.items()},
    }
    with (work / "runtime.log").open("w") as log:
        proc = subprocess.run(
            command, cwd=work, env=local, stdout=log, stderr=subprocess.STDOUT, timeout=250
        )
    record["returncode"] = proc.returncode
    record["sha256"] = {k: sha256(v) for k, v in files.items() if v.is_file()}
    counts = loadmat(files["counts"])
    record["version"] = str(counts["runtime"][0])
    check_counts(payload["z"], counts, ("njs", "nljs", "nhljs"))
    record["counts_match"] = True
    ll = counts["ll"].item()
    observed = fit.trace[0, -1, 0]
    if np.isfinite(ll):
        record.update(
            ll_reference=ll,
            ll_recorded=float(observed),
            ll_error=float(abs(ll - observed)),
            ll_match=bool(np.isclose(observed, ll, atol=1e-8, rtol=1e-10)),
        )
    proc.check_returncode()
    capture = loadmat(files["capture"])
    record["simulated_sizes"] = [
        len(np.unique(capture["z_mc"][:, :level], axis=0)) for level in (1, 2, 3)
    ]
    record.update(compare_capture(fit, state, draws, capture, loadmat(files["result"])))
    check(record.get("ll_match"), "likelihood discrepancy")


def summarize(records, stable_control=False):
    groups = defaultdict(list)
    for row in records:
        if "error" in row:
            continue
        for i, name in enumerate(["ATE"] if row["scenario"] == "scenario3" else ["RD", "RR"]):
            groups[(row["scenario"], row["policy"], name)].append(
                [row[k][i] for k in ("multiply", "divide", "fitted")]
            )
    lines = [
        "# Fixed-state replay with common predictions",
        "",
        "Single terminal states from the 58 fits at the launcher sizes. The reference used "
        "the saved model parameters and independently simulated 1,000 predictive covariates per state. "
        "The Python evaluations use those covariates, the same prior integrals and the same "
        "epsilon rule. The checks are conditional on these inputs.",
        "",
        f"Of {len(records)} states, {sum(r.get('counts_match', False) for r in records)} matched every count, "
        f"{sum(r.get('ll_match', False) for r in records)} matched the recorded log likelihood and "
        f"{sum('fitted' in r for r in records)} matched all per-row predictions and effects.",
        "",
        "Signed changes use the later calculation minus the earlier one. The first change "
        "replaces multiplication by division on the simulated paths. The second switches "
        "from simulated to fitted paths and counts. Absolute changes are averaged after "
        "taking absolute values separately for each fitted state. Failed cases are excluded "
        "from changes and listed below.",
        "",
        "| Workflow | Fit policy | Measure | States | Division | Absolute | Fitted counts | Absolute |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, values in sorted(groups.items()):
        diff = np.diff(values, axis=1)
        metrics = np.column_stack((diff.mean(axis=0), np.abs(diff).mean(axis=0))).ravel()
        lines.append(
            "| " + " | ".join([*key, str(len(diff)), *(f"{x:.6g}" for x in metrics)]) + " |"
        )
    lines.extend(
        [
            "",
            "These changes concern one draw per fit. They do not estimate posterior bias. "
            "The Octave run uses the documented temporary count-column preallocation. Direct MATLAB "
            "parity is unverified.",
            "",
            "[Manifest](manifest.json) · [State measurements](measurements.json) · "
            "[Criteria](reference_replay_protocol.md)",
            "",
        ]
    )
    if stable_control:
        lines[2:2] = [
            "**Sensitivity check.** The temporary functions use the negative logit for "
            "the occupied control probabilities. The prior complement is unchanged. "
            "See the [control probability protocol](control_probability_protocol.md).",
            "",
        ]
    for r in records:
        if "error" in r:
            key = r["run_id"]
            lines.append(f"- [{key}]({key}/error.txt)")
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", choices=("octave", "matlab"), default="octave")
    cli.add_argument("--executable", type=Path)
    cli.add_argument(
        "--stable-control",
        action="store_true",
        help="Test the occupied control complement in temporary source copies",
    )
    args = cli.parse_args()
    if args.engine != "octave" and args.stable_control:
        cli.error("The control sensitivity was designed for Octave")
    cmd, env = interpreter(args.engine, args.executable)
    home = storage_root()
    reference = (home / "references" / "matlab" / COMMIT).resolve(strict=True)
    source = verify_reference(reference)
    check(len(source) == 59, "MATLAB file count")
    check(sha256(PROTOCOL) == sha256(home / "references/protocol-replay.md"), "archived protocol")
    records = list(cases(home))
    check(len(records) == 58, "launcher count")
    tag = "-control" if args.stable_control else "-replay"
    out = home / "comparisons" / unique_id(args.engine + tag)
    out.mkdir()
    print(out, flush=True)
    script = out / "replay_state.m"
    paths = [
        PROTOCOL,
        HERE / script.name,
        Path(__file__),
        HERE / "check_reference_runtime.py",
        HERE / "check_store.py",
        HERE / "study_ledger.py",
    ]
    if args.stable_control:
        protocol = PROTOCOL.with_name("control_probability_protocol.md")
        check(
            sha256(protocol) == sha256(home / "references/protocol-control.md"), "control protocol"
        )
        paths.append(protocol)
    for p in paths:
        shutil.copyfile(p, out / p.name)
    with tempfile.TemporaryDirectory(dir=os.getenv("CDP_SCRATCH")) as tmp:
        scratch = Path(tmp).resolve()
        edits = prepare_copies(reference, scratch, args.engine, args.stable_control)
        env.update(
            CDP_MATLAB_REFERENCE=str(reference),
            CDP_OCTAVE_ADAPTER=str(scratch),
            CDP_RUNTIME_FIXTURE=str(script),
        )
        command = (
            [str(cmd), "-qf", "--no-history", str(script)]
            if args.engine == "octave"
            else [str(cmd), "-batch", "run(getenv('CDP_RUNTIME_FIXTURE'))"]
        )
        write_json(
            out / "manifest.json",
            dict(
                engine=args.engine,
                executable=str(cmd),
                executable_sha256=sha256(cmd),
                source_commit=COMMIT,
                source=source,
                edits=edits,
                export=EXPORT,
                files={p.name: sha256(p) for p in paths},
                states=records,
            ),
        )
        for index, record in enumerate(records, 1):
            start = time.perf_counter()
            try:
                replay(home, out, scratch, env, command, record)
            except Exception as error:
                record["error"] = f"{type(error).__name__}: {error}"
                write_text(out / record["run_id"] / "error.txt", traceback.format_exc())
            record["seconds"] = time.perf_counter() - start
            write_json(out / "measurements.json", records[:index])
            print(index, record["run_id"], record.get("error", "ok"), flush=True)
    check(source == verify_reference(reference), "reference changed")
    write_text(out / "report.md", summarize(records, args.stable_control))
    if any("error" in r for r in records):
        raise SystemExit("Failed comparisons preserved in the replay report.")


if __name__ == "__main__":
    main()
