# Causal Dirichlet Mixture

CDP fits a three-level Bayesian mixture to individual observations with a binary treatment, binary or continuous outcome and mixed baseline covariates. Outcome clusters contain treatment clusters, which contain covariate clusters. Each posterior draw integrates both potential outcomes over the **same** population of predictive covariates. A binary fit provides the average risk difference and the ratio of marginal risks.

This is a Python implementation of [Lin et al. (2020)](https://doi.org/10.1145/3379500). The default `policy="validated"` follows the joint probability model. Several executable details differ in the [pinned MATLAB code](https://github.com/Chrisejorge/Causal_Dirichlet_Mixture/tree/bf375b7f8d2eeb2d262246a67f4f1b4fdc77d059). Read the [scientific audit](docs/scientific_audit.md) before using `policy="matlab"` for comparison.

**Research status.** All three workflows ran on the original datasets. The five prespecified synthetic bias checks passed. In the longer four-chain study, eight of ten fits on the 84-covariate datasets had ATE convergence warnings. All 105 fits in that study raised at least one diagnostic warning. Inspect individual fits before interpreting them. See [validation results](docs/validation.md) and [saved studies](docs/evidence.yaml). GNU Octave ran selected source functions. MATLAB execution, paper-level replication and general coverage calibration remain unverified.

## Installation

For the dedicated workstation environment, from this checkout in Bash, run

```bash
source scripts/environment.sh
python --version
cdp --help
```

For a new installation choose paths before sourcing the script. It sets the Python search path for executables, cache locations, temporary directory and single-threaded BLAS defaults. Conda and uv must be available on PATH for these setup commands.

```bash
export CDP_HOME=/data/linadi/datasets/CDP
export CDP_SCRATCH=/scratch/users/linadi/projects/cdp
export CDP_CACHE=/scratch/users/linadi/cache/cdp
export CDP_ENV=/scratch/users/linadi/conda_envs/cdp_py312
source scripts/environment.sh
mkdir -p "$CDP_HOME" "$CDP_SCRATCH" "$CDP_CACHE"
conda create --yes --prefix "$CDP_ENV" python=3.12
uv pip install --python "$CDP_ENV/bin/python" -c constraints/py312-linux.txt -e '.[dev,fast,blocks]'
uv pip check --python "$CDP_ENV/bin/python"
```

Use Python 3.12 or later. An ordinary `python -m pip install .` installs the core package. Install `.[fast]` to opt into the Numba assignment loop with `backend="numba"`. Compilation has a startup cost. Persistent experiments use POSIX file locking and directory synchronization. Tests and command line experiments were run on Linux with Python 3.12. See [validation](docs/validation.md) for benchmarks.

## Python API

This short example exercises the interface. Increase the budget and check mixing before interpreting results.

```python
from cdp import CausalDirichletMixture
from cdp.experiments.simulation import simulate

observations = simulate(n=100, seed=247, outcome_type="binary")
model = CausalDirichletMixture(
    outcome_type="binary",
    n_iterations=120,
    burn_in=40,
    n_chains=2,
    effect_interval=4,
    random_state=42,
)
model.fit(**observations, binary_covariates=[0])
print(model.summary())
print(model.estimate_ate())
print(model.estimate_relative_risk())
print(model.result_.warnings)
draws = model.posterior_samples["ate"]  # (2 chains, 20 retained draws)
fig = model.plot_diagnostics()
```

* Call `model.fit(X=X, treatment=T, outcome=Y, binary_covariates=[0, 1])` on your observations. Supply an n-by-p NumPy array or pandas DataFrame. Pass integer column positions or names for the binary columns. Other columns are treated as continuous. Match pandas indices. Encode binary data as 0 and 1 with both treatment levels present.
* Use NaN, NumPy masks or `missing_mask=` with a boolean matrix where True means unavailable. Outcomes and treatments must be observed. Every covariate needs at least one observed value. Continuous scaling uses observed sample means and sample SDs. Missing values start from an observed mean or binary mode. Sampling updates missing entries in each chain.
* `result_.imputation_mean` and `result_.imputation_last` have one row per chain and one column per pair in `result_.missing_indices`. Indices use original, zero-based columns and imputed values use the original units. A binary posterior mean estimates the probability of 1.
* `estimate_ate()` returns a dictionary with mean, median, SD, equal-tailed interval, width and diagnostics. For binary outcomes it equals `estimate_risk_difference()`. `posterior_samples` also exposes `control`, `treated` and binary `relative_risk`. Use `outcome_type="continuous"` for Gaussian outcomes.
* `result_.traces` includes concentration parameters, occupied counts at all levels and the conditional complete-data log likelihood. `result_.acceptance_rates` reports MH rates per chain. The plot method returns a Matplotlib figure. Call `fig.show()` in a graphical session or `fig.savefig(path)` to export.

In-memory fitting creates no experiment directory. To save or reload a compact posterior explicitly, continue with

```python
import os
from pathlib import Path

destination = Path(os.environ["CDP_HOME"]) / "examples" / model.result_.info["run_id"]
model.save(destination)
restored = CausalDirichletMixture.load(destination)
```

The loader also accepts a CLI run directory. Use CLI checkpoints to continue interrupted sampling. Runnable examples are in [binary.py](examples/binary.py), [continuous.py](examples/continuous.py) and [missing.py](examples/missing.py).

## Experiments

The following commands use the same estimator as the Python API. Only `prepare-data` may need network access. It clones the pinned repository under the external reference store if absent. Use `cdp prepare-data --reference /path/to/checkout` for an existing checkout at the required commit. A global `--root /path/to/store` before any subcommand overrides CDP_HOME.

```bash
source scripts/environment.sh
export MPLBACKEND=Agg
cdp prepare-data
cdp run --config configs/experiments/scenario1.yaml --dry-run
cdp run --config configs/experiments/scenario1.yaml
cdp run --config configs/experiments/scenario1_mar.yaml
cdp run --config configs/experiments/scenario3.yaml
cdp list
```

Each launch prints a batch ID, unique run IDs and a report path. For IDs copied from `cdp list`, use the commands below. The first example IDs refer to two stored runs on the workstation.

```bash
run_id=run-20261220T145837Z-84700b27a4ad44e8
another_id=run-20261220T145837Z-2faea04095274ec8
cdp status "$run_id"
cdp report "$run_id"
cdp compare "$run_id" "$another_id"
# For interrupted work, replace the example below with a recorded run or batch ID
# cdp resume "$run_id"
```

| YAML under configs/experiments | Intended use |
|---|---|
| `scenario1.yaml`, `scenario1_mar.yaml`, `scenario3.yaml` | Short workflow examples. Two 120-sweep chains with 20 evaluations per chain |
| `validation_*.yaml` | Six registered original and independently generated validation cohorts |
| `scenario3_parent.yaml` | Separate n=250 sensitivity analysis with conditional leaves and Gaussian parent moves, using the fast extra |
| `scenario3_treatment.yaml`, `scenario3_treatment_panel.yaml` | Add treatment-group moves for IDs 1–3 and 4–10 respectively. Requires both fast and blocks extras |
| `thesis_sim7.yaml` | Ten independent four-covariate mixtures based on the thesis, with the fast extra |
| `thesis_sim7_validated.yaml`, `thesis_sim7_paper.yaml` | Same four-covariate inputs at the original sampling budget under each policy, with the fast extra |
| `paper_*.yaml` | Full sample-size grid and original computational budget using the source comparison policy. The known malformed input is excluded |

Custom YAML can set `model` inline or override values from a `model_file` relative to the experiment file. The following configuration needs no reference download.

```yaml
scenario: synthetic_continuous
sizes: [100, 300]
replicates: [1, 2, 3]
seed: 42
jobs: 2
checkpoint_interval: 100
storage: standard
figures: true
model:
  n_iterations: 1000
  burn_in: 300
  n_chains: 4
  effect_interval: 5
  n_prior_draws: 512
  n_predictive: 256
  mh_proposal: preconditioned
  mh_scale: 2.4
  mh_steps: 4
```

* `jobs` controls independent fits in separate CPU processes. Chains within a fit run sequentially. Seeds depend on the experiment seed, workflow, size and replicate. Each chain has separate streams for fitting, posterior prediction and prior integration. Changing the prediction budget leaves the Gibbs stream unchanged.
* `n_iterations` includes burn-in. By default effects are evaluated at positive multiples of `effect_interval` strictly after `burn_in`. Specify `effect_start` to anchor the schedule. The paper configuration starts at 2,000 inclusive, evaluates every 100 sweeps up to 10,000, and uses five auxiliaries, 10,000 prior draws and 1,000 predictive observations.
* [ModelConfig](src/cdp/config.py) lists the hyperparameters, algorithm options and validation rules. Defaults include the independent Gaussian prior, isotropic MH proposal, observed-data scaling, k-means and five paired proposals. `initialization="ward"` uses hierarchical clustering. `check_every` enables periodic cluster-state verification.
* `new_leaf="conditional"` integrates the covariate likelihood for new leaves and samples a new leaf from its one-observation posterior. The default `"prior"` retains the original auxiliary proposal. The optional update reduced high-dimensional runtime here. Both showed cluster sensitivity. See the [derivation and limitations](docs/mathematics.md).
* For validated Gaussian fits, `parent_move_interval=10` also updates the outcome parent of one treatment cluster every ten sweeps, integrating over the regression coefficients. This optional transition has no MATLAB counterpart. The default zero disables it. Agreement between ATE series can coexist with poor mixing lower in the hierarchy.
* The optional `.[blocks]` extra provides Pólya–Gamma draws. Set `treatment_move_interval=10` to move a whole covariate cluster between treatment groups within an outcome group every ten sweeps. It accepts binary or continuous outcomes under the validated policy and defaults to off. The [derivation](docs/mathematics.md) and [tests](tests/unit/test_treatment_move.py) describe what the update changes.
* The MAR experiment generates deletions separately from fitting. The default masks unavailable values before fitting. Only the explicit MATLAB policy for the simulated original MAR experiment reconstructs its complete-data initialization. Do not use that experiment to assess leakage-free imputation.

## Storage and recovery

| Under CDP_HOME | Contents |
|---|---|
| `datasets/original` | Byte-preserved source files and manifest with checksums and validation status |
| `datasets/processed` | Verified X, treatment and outcome only |
| `datasets/synthetic`, `datasets/real_world` | Generated inputs and reserved real-data storage. Simulation truths are separate |
| `references/matlab`, `references/python` | Pinned source and versioned Python source snapshots |
| `runs/<id>` | Manifest, resolved YAML, environment, status, events, checkpoints, posterior, diagnostics, report |
| `comparisons/<id>` | Batch summaries, exclusions, paired comparisons and study reports |

All storage modes keep compact posterior samples, scalar traces, acceptance counts, imputation summaries and two valid checkpoint generations per chain. `minimal` skips figures, `standard` saves them by default and `full` additionally records compressed memberships, active parameters and current imputations at each effect draw. Use `--dry-run` for an approximate uncompressed space estimate before a large run.

Resume checks the input files, masking, settings, package fingerprint and environment. At load time it verifies hashes and state invariants, falls back to the previous valid generation with a warning, and refuses incompatible state. Single-writer locks protect runs and batches. Logs preserve failed attempts.

Use `cdp resume RUN_ID` for one interrupted fit or `cdp resume BATCH_ID` to retry all incomplete members with their original settings. On a keyboard interrupt or termination of the main CLI process, cooperating parallel workers checkpoint at a completed sweep. Unstarted jobs remain queued. Completed fits are skipped. `cdp report RUN_ID` reads the stored report. Add `--refresh` to regenerate its report, scores and figures with the installed code. See [the handoff](docs/next_session.md) for exact verification commands and evidence locations.

## Scientific use and verification

Interpret effects under consistency, exchangeability conditional on the measured pre-treatment covariates and adequate overlap. Missing-data inference assumes ignorable missingness. No diagnostic can establish those assumptions. Priors use empirical regression centers. Inspect ESS, rank split R-hat, MCSE, acceptance rates and multiple initializations. One chain cannot estimate between-chain R-hat.

```bash
pytest -q tests/unit tests/integration
pytest -q -s tests/statistical
pytest -q tests/regression
ruff check src scripts examples tests
python scripts/check_store.py
```

The storage check requires the prepared external reference. Tests write to temporary stores. Offline reference tests run when CDP_HOME points to a store with the pinned checkout. The portable tests use synthetic inputs and require no download. See [mathematics](docs/mathematics.md), [MATLAB mapping](docs/matlab_mapping.md), [audit](docs/scientific_audit.md), [validation](docs/validation.md) and [implementation status](docs/implementation_status.md).

To browse the archived validation results locally, open the `index.html` under the `effects` comparison listed in [evidence.yaml](docs/evidence.yaml). This standalone page combines posterior intervals, exact retained draws, diagnostic flags and links to the run reports. Switch between the multichain study and matched policies. Select an interval, then highlight a chain or inspect a sweep. No web server is required. Rebuild it with `python scripts/effect_report.py` using the corresponding study store. The study scripts use `docs/evidence.yaml` by default. Set `CDP_EVIDENCE` to a separate YAML ledger when analyzing new batches.
