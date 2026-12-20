"""Profile the shared sampler on pinned data, save small numerical references and compare."""

import argparse
import cProfile
import io
import pstats
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from cdp import ModelConfig
from cdp.data.preprocessing import prepare_data
from cdp.distributions.priors import Priors
from cdp.experiments.datasets import load_inputs, reference_record, scenario1_mask
from cdp.experiments.storage import (
    read_json,
    read_npz,
    storage_root,
    write_json,
    write_npz,
    write_text,
)
from cdp.inference.sampler import Chain
from cdp.results import peak_memory_mib


def run_case(name, output, reference, repeats, n_iterations, backend, new_leaf):
    home = storage_root()
    record = reference_record(
        home, "scen3" if name == "scenario3" else "scen1", 250 if name == "scenario3" else 100, 1
    )
    inputs = load_inputs(home / "datasets", record)
    mask = scenario1_mask(inputs, np.random.default_rng(852)) if name == "scenario1_mar" else None
    cfg = ModelConfig(
        backend=backend,
        new_leaf=new_leaf,
        n_iterations=n_iterations,
        burn_in=5,
        n_auxiliary=5,
        effect_interval=5,
        n_predictive=256,
        n_prior_draws=512,
        mh_steps=4,
        imputation_scale=0.7,
        random_state=7654,
        outcome_type=record["outcome_type"],
    )
    data = prepare_data(
        **inputs, missing_mask=mask, binary_covariates=record["binary_covariates"], config=cfg
    )
    prior = Priors.estimate(data, cfg)

    def new():
        return Chain.create(data, cfg, prior, 0)

    start = perf_counter()
    new().run(until=2)
    startup = perf_counter() - start
    timings = []
    for _ in range(repeats):
        chain = new()
        start = perf_counter()
        chain.run()
        timings.append(perf_counter() - start)
    arrays = dict(
        effects=chain.effects,
        trace=chain.trace,
        acceptance=chain.acceptance,
        imputed=chain.data.x[chain.data.mask],
        **chain.state.arrays(),
    )
    write_npz(output / f"{name}.npz", **arrays)
    stats = dict(
        setup_and_first_two_sweeps=startup,
        seconds=timings,
        median_seconds=median(timings),
        peak_rss_mib=peak_memory_mib(),
        iterations=n_iterations,
        config=cfg.to_dict(),
        dataset=record["dataset_id"],
    )
    if reference is not None:
        prior_stats = read_json(reference / f"{name}.json")
        if prior_stats["config"].get("new_leaf", "prior") != cfg.new_leaf:
            raise ValueError("Array comparisons require the same proposal")
        stats["speedup"] = prior_stats["median_seconds"] / stats["median_seconds"]
        base = read_npz(reference / f"{name}.npz")
        stats["exact"] = {k: bool(np.array_equal(v, base[k])) for k, v in arrays.items()}
        stats["max_abs_error"] = {
            k: float(np.abs(v - base[k]).max(initial=0)) for k, v in arrays.items()
        }
        for k, v in arrays.items():
            np.testing.assert_allclose(v, base[k], rtol=1e-12, atol=1e-12, err_msg=k)
    write_json(output / f"{name}.json", stats)
    prof = cProfile.Profile()
    prof.runcall(new().run)
    prof.dump_stats(str(output / f"{name}.prof"))
    buf = io.StringIO()
    for key in ("cumtime", "tottime"):
        pstats.Stats(prof, stream=buf).strip_dirs().sort_stats(key).print_stats(30)
    write_text(output / f"{name}.txt", buf.getvalue())
    print(name, stats, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--backend", choices=("numpy", "numba"), default="numpy")
    parser.add_argument("--new-leaf", choices=("prior", "conditional"), default="prior")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sweeps", type=int, default=30)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    with threadpool_limits(1):
        for name in ("scenario1", "scenario1_mar", "scenario3"):
            run_case(
                name,
                args.output,
                args.reference,
                args.repeats,
                args.sweeps,
                args.backend,
                args.new_leaf,
            )


if __name__ == "__main__":
    main()
