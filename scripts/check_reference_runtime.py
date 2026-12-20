"""Execute independent fixtures against the pinned .m files. Never edit the reference."""

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from cdp.clustering.assignment import path_table
from cdp.clustering.state import ClusterState
from cdp.config import ModelConfig
from cdp.data.preprocessing import prepare_data
from cdp.effects.estimators import contrasts, summarize
from cdp.effects.integration import Mixture, PriorDraws, conditional_means
from cdp.experiments.datasets import COMMIT
from cdp.experiments.storage import read_json, sha256, storage_root, unique_id, write_json
from cdp.inference.gibbs import log_likelihood


def hand_effects(counts, power):
    """Same X density for both components. Normalization removes it and the intercept."""
    weight = np.asarray(counts, dtype=float) ** power
    w1 = weight * [0.8, 0.3]
    w0 = weight * [0.2, 0.7]
    treated = w1 @ [0.9, 0.6] / w1.sum()
    control = w0 @ [0.2, 0.4] / w0.sum()
    return dict(
        rd=treated - control,
        rr=treated / control,
        ate=w1 @ [3, -0.5] / w1.sum() - w0 @ [1, -1] / w0.sum(),
    )


def policy_effects(counts, multiply):
    """Use exactly the root counts from the interpreter, conditioning on the same paths."""
    counts = np.asarray(counts, dtype=int)
    labels = np.arange(2)
    table = path_table(counts, counts, counts, labels, labels, np.full(3, 1e-24), multiply=multiply)
    prior = PriorDraws(np.zeros((2, 3)), np.zeros((2, 2)))
    effects = {}
    for kind, beta in [
        ("binary", [[-np.log(4), np.log(36), 0], [np.log(2 / 3), np.log(9 / 4), 0]]),
        ("continuous", [[1, 2, 0], [-1, 0.5, 0]]),
    ]:
        cfg = ModelConfig(outcome_type=kind, policy="matlab" if multiply else "validated")
        mix = Mixture(
            table,
            np.array(beta),
            np.array([[np.log(4), 0], [np.log(3 / 7), 0]]),
            np.full((2, 1), 0.5),
            np.empty((2, 0)),
            np.empty((2, 0)),
        )
        y = conditional_means(np.array([[0.0], [1.0]]), mix, prior, cfg)
        result = contrasts(y, cfg.binary)
        if cfg.binary:
            effects.update(rd=result[2], rr=result[3])
        else:
            effects.update(ate=result[2])
    return effects


def likelihoods():
    out = {}
    for kind, y in [("binary", [1, 0, 0, 1, 1]), ("continuous", [2, -1, 0.2, 1, 0.9])]:
        cfg = ModelConfig(outcome_type=kind, policy="matlab", standardize=False)
        x = np.array([[0, 1.2], [1, -0.7], [0, 0], [1, 0.8], [0, 0.4]])
        data = prepare_data(x, [0, 1, 0, 1, 0], y, cfg, [0])
        state = ClusterState.empty(data, cfg)
        for rows in ([0, 1, 2], [3, 4]):
            root = state.create(0)
            child = state.create(1, root)
            leaf = state.create(2, child)
            for i in rows:
                state.add(i, root, child, leaf)
        state.beta[:2] = [[0.2, 1.5, -0.2, 0.1], [-0.5, 0.35, 0.15, 1.1]]
        state.sigma2[:2] = [1.4, 0.9]
        state.gamma[:2] = [[-0.7, 0.1, 1.2], [0.5, 0.2, -0.4]]
        state.pi[:2, 0] = [0.3, 0.75]
        state.mean[:2, 0] = [0.1, 0.6]
        state.variance[:2, 0] = [2.0, 0.5]
        state.validate()
        out["ll_" + kind] = log_likelihood(state, data, cfg)
    return out


def expectation(rate):
    def conditional(eta):
        p = 1 / (1 + rate - np.log(eta))
        return 6 * eta * (1 - eta) * (2 + p) / (2 - np.log(eta))

    return quad(conditional, 0, 1, epsabs=1e-13, epsrel=1e-12)[0]


def assess(raw):
    checks = []

    def check(name, value, expected, tol=1e-10):
        ok = value is not None and np.allclose(value, expected, rtol=0, atol=tol)
        checks.append(dict(name=name, observed=value, expected=expected, atol=tol, passed=bool(ok)))

    a, b, extra = raw["counts"]
    check("two simulated roots", int(a > 0 and b > 0 and extra == 0 and a + b == 80), 1, 0)
    for power in [1, 3]:
        expected = hand_effects([a, b], power)
        measured = policy_effects([a, b], power == 3)
        for key in expected:
            check(f"python_{key}_power_{power}", measured[key], expected[key])
            if power == 3:
                check(f"source_{key}", raw.get(key), expected[key])
    for key, value in likelihoods().items():
        check(key, raw.get(key), value)
    values = summarize(np.arange(1.0, 81.0), 0.95, 2.5, matlab=True)
    expected = [40.5, np.sqrt(540), 0, 76]
    check("python_summary", [values[key] for key in ["median", "sd", "covered", "width"]], expected)
    for key in ("rd_stats", "rr_stats"):
        check(key, raw.get(key), expected)
    missing = raw.get("missing", [None] * 3)
    p = 8 / 11
    for i in range(2):
        check(f"missing_Y{i}", missing[i], p, 5 * np.sqrt(p * (1 - p) / 100000))
    check("missing_same", missing[2], 0, 0)
    check("gaussian", raw.get("gaussian"), [16 / 9, 4 / 9, 9 / 11], 0.05)
    singleton = raw.get("singleton", [None, None])
    check("shared_variance", singleton[0], 0, 0)
    check("singleton_precision", singleton[1], 0.9, 0.05)
    check("singleton_draws", singleton[2:] or None, [0, 0, 1, 1], 0.08)
    check("concentration", raw.get("concentration"), expectation(1), 0.017)
    return dict(
        checks=checks, corrected_concentration=expectation(2), linear_fitted=hand_effects([3, 2], 1)
    )


def verify_reference(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain"):
        raise ValueError("Expected clean pinned reference tree")
    return {str(p.relative_to(path)): sha256(p) for p in path.rglob("*.m")}


def preallocate(reference, folder):
    """Write two temporary copies. Reject an unexpected source or any other edits."""
    changes = {}
    before = b"Njs_mc = zeros(k_mc,0);"
    after = b"Njs_mc = zeros(k_mc,1);"
    for kind in ("binary", "continuous"):
        name = "compute_effect_" + kind
        path = reference / "effect" / (name + ".m")
        content = path.read_bytes()
        if content.count(before) != 1:
            raise ValueError(f"Unexpected {name} allocation")
        target = folder / path.name
        target.write_bytes(content.replace(before, after))
        changes[name] = dict(
            source_sha256=sha256(path),
            temporary_sha256=sha256(target),
            path=str(target),
            original=before.decode(),
            replacement=after.decode(),
        )
    return changes


def interpreter(engine, executable=None):
    """Resolve a local interpreter and its subprocess-only library paths."""
    env = os.environ.copy()
    env.pop("CDP_OCTAVE_ADAPTER", None)
    local = env.get("CDP_OCTAVE_HOME")
    cmd = executable
    if engine == "octave" and local:
        prefix = Path(local).resolve()
        cmd = cmd or prefix / "bin/octave-cli"
        lib = prefix / "lib/x86_64-linux-gnu"
        env.update(
            OCTAVE_HOME=str(prefix),
            OCTAVE_EXEC_HOME=str(prefix),
            LD_LIBRARY_PATH=os.pathsep.join(
                map(str, [prefix / "lib", lib, *lib.glob("octave/[0-9]*")])
            ),
            OCTAVE_HISTFILE=os.devnull,
        )
        [stats] = list((prefix / "share/octave/packages").glob("statistics-*"))
        env["CDP_OCTAVE_STATS"] = str(stats)
    cmd = cmd or shutil.which("octave-cli" if engine == "octave" else "matlab")
    if not cmd:
        raise SystemExit("Interpreter unavailable. Set --executable or CDP_OCTAVE_HOME")
    cmd = Path(cmd).resolve(strict=True)
    return cmd, env


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", choices=("octave", "matlab"), default="octave")
    cli.add_argument("--executable", type=Path)
    cli.add_argument(
        "--assignments", action="store_true", help="Run allocation and logistic fixtures"
    )
    cli.add_argument(
        "--octave-preallocate",
        action="store_true",
        help="Run temporary effect functions with a k-by-1 count array",
    )
    args = cli.parse_args()
    if args.octave_preallocate and (args.engine != "octave" or args.assignments):
        cli.error("The preallocation experiment is for Octave effect functions only")
    home = storage_root()
    reference = (home / "references" / "matlab" / COMMIT).resolve(strict=True)
    digest = verify_reference(reference)
    if len(digest) != 59:
        raise ValueError("Expected 59 source files")
    cmd, env = interpreter(args.engine, args.executable)
    label = "octave-column" if args.octave_preallocate else args.engine
    folder = home / "comparisons" / unique_id(label + "-assignment" if args.assignments else label)
    folder.mkdir()
    print(folder, flush=True)
    if args.assignments:
        from assignment_checks import assess_assignments

        driver = Path(__file__).with_name("assignment_fixtures.m")
        shutil.copyfile(driver.with_name("assignment_checks.py"), folder / "assignment_checks.py")
    else:
        driver = Path(__file__).with_name("reference_fixtures.m")
    script = folder / driver.name
    shutil.copyfile(driver, script)
    shutil.copyfile(__file__, folder / Path(__file__).name)
    output = folder / "observed.json"
    env.update(
        CDP_RUNTIME_RESULT=str(output),
        CDP_MATLAB_REFERENCE=str(reference),
        CDP_RUNTIME_FIXTURE=str(script),
    )
    options = (
        ["-qf", "--no-history", str(script)]
        if args.engine == "octave"
        else ["-batch", "run(getenv('CDP_RUNTIME_FIXTURE'))"]
    )
    meta = dict(
        engine=args.engine,
        source_commit=COMMIT,
        source=digest,
        executable=str(cmd),
        executable_sha256=sha256(cmd),
        fixture_sha256=sha256(script),
    )
    start = time.perf_counter()
    with (
        tempfile.TemporaryDirectory(dir=env.get("CDP_SCRATCH")) as tmp,
        (folder / "runtime.log").open("w") as stream,
    ):
        edits = {}
        if args.octave_preallocate:
            edits = preallocate(reference, Path(tmp))
            env["CDP_OCTAVE_ADAPTER"] = tmp
        meta["compatibility_edits"] = edits
        write_json(folder / "manifest.json", meta)
        done = subprocess.run(
            [str(cmd), *options],
            cwd=folder,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=1200,
            check=False,
        )
    meta.update(
        seconds=time.perf_counter() - start,
        exit_code=done.returncode,
        unchanged=verify_reference(reference) == digest,
    )
    write_json(folder / "manifest.json", meta)
    done.check_returncode()
    raw = read_json(output)
    if raw["engine"] != args.engine or not meta["unchanged"]:
        raise ValueError("Reference or interpreter changed")
    for name, where in raw["functions"].items():
        if name in edits:
            if where != edits[name]["path"]:
                raise ValueError(f"Wrong preallocation fixture for {name}")
            continue
        if Path(where).relative_to(reference).as_posix() not in digest or Path(where).stem != name:
            raise ValueError(f"Unexpected implementation of {name}")
    results = assess_assignments(raw) if args.assignments else assess(raw)
    write_json(folder / "checks.json", results)
    failed = [r for r in results["checks"] if not r["passed"]]
    print(args.engine, raw["version"], len(results["checks"]), "checks", len(failed), "failed")
    if failed or raw["errors"]:
        print(raw["errors"], failed)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
