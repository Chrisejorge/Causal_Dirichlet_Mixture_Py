# Reading a fitted CDP model

The [README](../README.md) covers installation and fitting. Start here
to analyze a saved result. A saved API model contains a compact
`posterior.npz`. An experiment stores the same file in
`runs/<id>/posterior/` and includes provenance, checkpoints, scoring,
reports and optional plots. Load either directory with the public API.

## Effects and uncertainty

The example below uses replicate 1 of the extended Scenario 1 MAR study.
For another fit, substitute its directory. Keep the chain dimension for
diagnostics. The corresponding complete-data example is
`run-20261220T151005Z-b1ec5e87b5194332` and the n=250 continuous example
is `run-20261220T151005Z-1e189cae7ed74217`.

```python
from pathlib import Path
import os

import numpy as np
import pandas as pd
from cdp import CausalDirichletMixture

home = Path(os.environ["CDP_HOME"])
run = home / "runs" / "run-20261220T151005Z-206c3e2d523146d6"
model = CausalDirichletMixture.load(run)
result = model.result_
print(model.summary().loc[["control", "treated", "ate", "relative_risk"]])
print(result.warnings)
print(result.acceptance_rates)

draws = model.posterior_samples
sweep = np.array(model.config.effect_iterations)
assert draws["ate"].shape == (model.config.n_chains, len(sweep))
print(pd.DataFrame(draws["ate"].T, index=sweep).median())
print(np.mean(draws["ate"] > 0))
```

Each column in the last DataFrame is one chain. The index is the
one-based Gibbs iteration. The final quantity is the estimated
posterior probability of a positive population risk difference under
the model and identifying assumptions. Its precision depends on mixing.
A positive effect can be desirable or harmful depending on the coding
of Y. No direction is preferred by the software.

* `control` and `treated` are marginal expected outcomes under each
  intervention, computed on a common set of posterior predictive X.
  `ate` is the within-draw treated mean minus the control mean.
* For binary Y, `risk_difference` aliases `ate` in
  `model.posterior_samples`. `relative_risk` is the ratio of marginal
  risks **within each posterior draw**. Use these draws to form a
  posterior interval. Dividing two posterior medians can give a
  different number. Internally, binary predictions use log risks so
  the ratio can remain well defined even at very small probabilities.
* For continuous Y only the first three quantities exist. Effects
  remain in the units of Y. A conditional regression coefficient on T
  generally differs from the population ATE because mixture weights
  depend on T and X.

## Time axes and diagnostic flags

| Object | Axes | Interpretation |
|---|---|---|
| `result.samples[name]` | chain, retained effect | The effect schedule already selected these values |
| `result.traces[name]` | chain, all sweeps | Includes burn-in. Contains log likelihood, occupied counts and concentrations |
| `result.acceptance` | chain, all sweeps, step, count | Steps are outcome, treatment and continuous imputation. Counts are accepted and attempted |
| `result.missing_indices` | missing cell, 2 | Zero-based row and original column position |
| `result.imputation_mean`, `result.imputation_last` | chain, missing cell | Original covariate units |

To examine post-burn-in counts, use
`result.traces["n_theta"][:, model.config.burn_in:]`. Do not discard
burn-in a second time from the effects. `alpha_theta`, `alpha_psi`
and `alpha_omega` are positive concentration values. Counts use the
names `n_theta`, `n_psi` and `n_omega`. The log likelihood is
conditional on the current partition and completed X. Its value is
unsuitable for comparing datasets with different measurements or
different missingness patterns.

`summary()` pools retained draws and reports equal-tailed intervals.
A posterior SD describes uncertainty about the estimand. MCSE describes
sampling error of the estimated posterior **mean**. Check bulk and tail
ESS and rank split R-hat. The warning thresholds are 400, 400 and 1.01.
A missing statistic, a stationary-looking count or a stable effect
alone cannot establish convergence. Check traces, individual chain
summaries and sensitivities. MH acceptance uses every sweep. A step
with no MH attempts has rate `None`. Binary imputation uses direct
conditional draws and the continuous outcome uses Gaussian updates.

## Missing cells

The following reads the selected fit, including the original input
column names and positions. Treat the binary posterior mean as an
estimated probability of one. The last imputation is one dependent
posterior draw per chain.

```python
meta = result.info["preprocessing"]
i, j = result.missing_indices.T
cells = pd.DataFrame({
    "row_position": i,
    "column_position": j,
    "column": np.asarray(meta["columns"])[j],
    "posterior_mean": result.imputation_mean.mean(axis=0),
})
print(cells.head())
```

Row labels are positional. Keep an external row-ID mapping if needed.
Every post-burn-in sweep contributes to imputation means, including
sweeps where the effect is skipped. Incomplete original studies with
simulated MAR have their mask-generation metadata in `results/input.json`.
The explicit source comparison reuses complete simulated values during
initialization. The default policy masks them first. Actual user masks
are always honored.

## Full state snapshots

To examine parameters and co-clustering, choose `storage: full` in
the YAML before sampling. A compressed state is saved for each retained
effect. This can require much more disk space than the default. The code
below applies to a completed full run. Set `run` to that run's directory
and reload its result first.

```python
result = CausalDirichletMixture.load(run).result_
first = result.config.effect_iterations[0]
file = run / "posterior" / "states" / "chain-000" / f"{first:012d}.npz"
with np.load(file, allow_pickle=False) as state:
    theta, psi, omega = state["z"].T
    second_shares_theta = theta[0] == theta[1]
    beta_for_first_subject = state["beta"][theta[0]]
    gamma_for_first_subject = state["gamma"][psi[0]]
    binary_probabilities = state["pi"][omega[0]]
    continuous_means = state["mean"][omega[0]]
    continuous_variances = state["variance"][omega[0]]
```

All three labels are zero-based and compact **within that draw**.
To estimate co-clustering probabilities, average the equality indicator
for a fixed pair of rows across draws. Never assume that a slot denotes
the same latent group at different iterations. The outcome design uses
intercept, T and X. Treatment uses intercept and X. For a Gaussian Y,
`sigma2[theta]` is a variance. In a binary fit it is unused.

Parameters use internal X order, with binary columns first. For internal
column r, `meta["order"][r]` is the original column position. Convert
a continuous internal mean m to original units with
`meta["center"][r] + meta["scale"][r] * m` and multiply its variance
by the square of that scale. Snapshot `imputed` entries use internal
units and the same cell sequence as `result.missing_indices`.
For a single full snapshot, a chain of zero-based index c is stored under
`chain-{c:03d}`. The two rotating checkpoint generations have their own
internal schema and support resumption. Use the CLI to restore them.

## When two estimates agree but the chains disagree

These saved fits use Scenario 3, n=250, ID 1, with four chains and
6,000 sweeps per chain. Both use conditional leaf proposals. At a
positive `parent_move_interval` the sampler can periodically move
an entire treatment group to a different Gaussian outcome cluster.
The [derivation](mathematics.md#optional-gaussian-parent-move)
explains this extra transition. It defaults to off.

```python
from pathlib import Path
import os
import numpy as np
from cdp import CausalDirichletMixture

base = Path(os.environ["CDP_HOME"]) / "runs"
ids = [
    "run-20261220T153730Z-4ddfb76784984f9a",
    "run-20261220T160651Z-4326d9686db444ba",
]
fits = [CausalDirichletMixture.load(base / name) for name in ids]
assert len({f.result_.info["preprocessing"]["checksum"] for f in fits}) == 1
a, b = (f.config.to_dict() for f in fits)
assert [k for k in a if a[k] != b[k]] == ["parent_move_interval"]

for fit in fits:
    cfg, result = fit.config, fit.result_
    counts = result.traces["n_omega"][:, cfg.burn_in:]
    print("Parent move interval", cfg.parent_move_interval)
    print("Chain medians", np.median(result.samples["ate"], axis=1))
    print("Changes in leaf count", np.count_nonzero(np.diff(counts, axis=1)))
    print(fit.summary().loc["ate", ["median", "ess", "ess_tail", "rhat", "mcse"]])
    print("Warnings", len(result.warnings))
```

| Parent move | Pooled ATE median | Range of chain medians | Bulk ESS | Tail ESS | R-hat | MCSE | Changes in leaf count |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | 2.299 | 2.025–2.666 | 19 | 248 | 1.1336 | 0.142 | 2 |
| Every 10 sweeps | 2.306 | 2.286–2.322 | 3,725 | 3,573 | 1.0001 | 0.008 | 1 |

The pooled medians differ by less than 0.01. Without the move, two
chains centered near 2.6 and two near 2.1. With the move all four
centered near 2.3. The second fit still had 17 warnings across its
monitored quantities. Its number of covariate clusters changed just
once across all four retained chain segments. A count can also stay
fixed while membership changes. Check the lower levels separately
before drawing conclusions about the partition.

For a new experiment, [scenario3_parent.yaml](../configs/experiments/scenario3_parent.yaml)
contains these settings across all ten n=250 replicates. See the
[ten-pair analysis](validation.md#gaussian-parent-move-and-endpoint-verification)
for changes in precision, point estimation and remaining uncertainty.
