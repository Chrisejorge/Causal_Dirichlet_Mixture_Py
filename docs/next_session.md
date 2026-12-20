# CDP handoff

The source is in `/home/linad/PythonProjects/Causal_Dirichlet_Mixture_Py`.
The initial checkout was empty on an unborn main branch. The files remain
uncommitted. Preserve the working tree, failed evidence, archived protocols
and the clean detached MATLAB reference. No commit or push was requested.

**Status on 20 December 2026** — All implementation and validation
workflows are complete. No batch needs resumption. Start with the
[validation summary](validation.md) and [remaining research questions](#next-research-step).
The following external paths are relative to `$CDP_HOME/comparisons`.

| Start here | Contents |
|---|---|
| `overview-20261220T184006Z-a794aed9508f4a6f/report.md` | Study index, linked evidence, costs and scope |
| `effects-20261220T183942Z-b9867955c6884486/index.html` | Offline comparison of 353 fits with original traces and diagnostic links |
| `full-grid-20261220T183728Z-70c22b3d812a47d5/report.md` | Both policies across all original sizes. Also see `pairs.csv`, `groups.json` and `estimates.png` |
| `integrity-20261220T183754Z-60d0c8fc9bb34773/verification.json` | 555/555 runs across 77 batches and 2,432 checkpoint generations verified |

## Environment

The dedicated Python 3.12.16 environment is
`/scratch/users/linadi/conda_envs/cdp_py312`. The cache is
`/scratch/users/linadi/cache/cdp`, the temporary working directory is
`/scratch/users/linadi/projects/cdp` and persistent data are under
`/data/linadi/datasets/CDP`. Override CDP_ENV, CDP_CACHE, CDP_SCRATCH or
CDP_HOME before sourcing the workstation defaults. From the checkout run

```bash
source scripts/environment.sh
export MPLBACKEND=Agg
export NUMBA_CACHE_DIR="$CDP_CACHE/numba-block-20261220"
reference="$CDP_HOME/references/matlab/bf375b7f8d2eeb2d262246a67f4f1b4fdc77d059"
git status --short --branch
git -C "$reference" status --short --branch
python --version
uv pip check --python "$CDP_ENV/bin/python"
cdp --version
ruff check src scripts examples tests
ruff format --check src scripts examples tests
pytest -q
python scripts/check_store.py
```

The workstation environment puts bytecode, Ruff, Numba, Matplotlib, Conda,
uv and pytest caches under `$CDP_CACHE`. An existing `PYTEST_ADDOPTS`
takes precedence over the pytest cache default. The original local
development caches were moved to `$CDP_CACHE/checkout-caches-6HwT7J1E`.
The path overrides do not change the sampler or the stored studies.

Reinstall from this checkout with
`uv pip install --offline --python "$CDP_ENV/bin/python" -c constraints/py312-linux.txt -e '.[dev,fast,blocks]'`
using the populated cache. The core wheel supports use without either
Numba or Pólya–Gamma draws. The multi-worker runner targets Linux.

The 205-test run with all extensions and the isolated core wheel test
(192 passed, 13 optional skips) are documented under [installation
checks](validation.md#installation-and-test-evidence). Verify both
release files, the archived protocols and the index from the checkout
after sourcing the environment.

```bash
distribution="$CDP_HOME/references/distributions/cdp-0.1.0-8859df31412a"
(cd "$distribution" && sha256sum -c SHA256SUMS)
cmp docs/validation_protocol.md "$CDP_HOME/references/protocol-tables.md"
cmp docs/reference_replay_protocol.md "$CDP_HOME/references/protocol-replay.md"
cmp docs/control_probability_protocol.md "$CDP_HOME/references/protocol-control.md"
python - <<'PY'
from pathlib import Path
import yaml
from cdp.experiments.storage import read_json, sha256, storage_root

studies = yaml.safe_load(Path("docs/evidence.yaml").read_text())
base = storage_root() / "comparisons"
index = read_json(base / studies["overview"] / "evidence.json")
for report in index["reports"].values():
    assert sha256(base / report["path"]) == report["sha256"], report["path"]
print(len(index["reports"]), "linked files verified")
PY
```

## Checkpoint and evidence

* [Implementation](implementation_status.md), [mathematics](mathematics.md),
  [audit](scientific_audit.md), [validation](validation.md) and
  [study IDs](evidence.yaml) describe the current evidence. Use the frozen
  [criteria](validation_protocol.md) and the matching archive under
  `$CDP_HOME/references`. The combined archive is `protocol-tables.md`.
  The later fixed-state checks have separate `protocol-replay.md` and
  `protocol-control.md` archives.
* The input registry is `$CDP_HOME/datasets/original/manifest.json`. There
  are 69 valid files. Preserve the excluded original scen3_n1000_run_ID4
  with its incomplete final row. Targets remain in separate scoring files.
  The external reference contains 59 MATLAB files at the pinned commit.
* The 160-fit original study ledger is
  `$CDP_HOME/comparisons/validation-20261220T155908Z-3f1e660422854cb2/report.md`.
  All 109 eligible short workflow checks completed. The 105 longer
  independent-replicate fits include 75 synthetic fits and 30 original
  fits. Keep sensitivity runs separate. All five prespecified independent
  synthetic bias screens passed. Original Scenario 3 has poor mixing.
* The follow-up with a Gaussian parent move improved the n=250 ATE
  diagnostics on ten datasets. See
  `$CDP_HOME/comparisons/outcome-partitions-20261220T161750Z-b54a97e32ce44c18/report.md`.
  The separate missing-value study covers 4,388 simulated deletions in
  `$CDP_HOME/comparisons/imputation-20261220T162034Z-e2cfb96488e34df1`.
  The treatment group move comparison and remaining covariate mixing
  concerns are in `$CDP_HOME/comparisons/treatment-partitions-20261220T164607Z-afb8ef921d454fd6`.
  The rule for an additional leaf transition experiment was not met.
* Raw results and logs per fit are in `$CDP_HOME/runs`. The source snapshot
  for a run is under `$CDP_HOME/references/python` at the relative path in
  its manifest. The project has no initial Git commit. External build,
  test, performance and failure logs live in `$CDP_SCRATCH/logs` and
  `$CDP_SCRATCH/profiles`. The first matched run predates the singleton
  reference update. Preserve both rounds.
* The 10,000-sweep, four-chain API verification is in
  `$CDP_HOME/comparisons/api-check-20261220T175803Z-2e96b50ad1314a15`.
  To verify the saved outputs, enter that folder after the environment
  setup, run `sha256sum -c SHA256SUMS`, then `python -I check.py compare`.
  The test checks exact reproducibility. This fit has ATE R-hat 1.039.

## Inspect or continue runs

For executable examples with a saved multichain result, per-cell
imputations and full-state labels, see [reading results](results.md).

```bash
cdp list
cdp status run-20261220T151005Z-1e189cae7ed74217
cdp report run-20261220T151005Z-1e189cae7ed74217
cdp run --config configs/experiments/scenario3_parent.yaml --dry-run
```

Use `cdp resume RUN_ID` or `cdp resume BATCH_ID` for incomplete runs under
the same package, interpreter and dependency versions. Fully completed
members are skipped. If code changed, extract the source ZIP named in
`manifest.json` into an empty scratch directory, verify its SHA-256 against
the manifest, then run `PYTHONPATH="$snapshot/src" python -m cdp.cli resume "$id"`
with the recorded interpreter and dependencies. Never restore over the
working checkout. A bad generation is quarantined after successful
fallback. Keep any damaged file and failed-attempt log for diagnosis.

## Executable checks

MATLAB is unavailable. The interpreter under scratch is isolated GNU
Octave 8.4.0 with statistics 1.6.3. The 31 Ubuntu packages were checked
against local package metadata and unpacked under scratch. No system
installation is required. The driver sets the library search path only
for the Octave subprocess. The original missing-library attempt remains in
`$CDP_SCRATCH/logs/octave-start.log`. To replay the tests in fresh folders,
run these from the Python checkout after the environment setup above.

```bash
export CDP_OCTAVE_HOME="$CDP_SCRATCH/octave-8.4/usr"
(cd "$CDP_CACHE/octave-debs" && sha256sum -c SHA256SUMS)
# This strict call is expected to exit 1 on Octave 8.4.0
python scripts/check_reference_runtime.py --engine octave
# These two calls should exit 0
python scripts/check_reference_runtime.py --engine octave --octave-preallocate
python scripts/check_reference_runtime.py --engine octave --assignments
```

The unmodified strict attempts passed 20/23 checks. The two effect
functions failed on dynamic resizing. Temporary copies with only the
count column preallocated passed 23/23. The separate allocation and
logistic tests passed 26/26 without edits. Use `python scripts/runtime_report.py`
to recheck the three strict and adapted attempts named in
[evidence.yaml](evidence.yaml). The original comparison is in
`$CDP_HOME/comparisons/runtime-20261220T170130Z-fc70942230f24a97`.
The allocation experiment is in
`$CDP_HOME/comparisons/octave-assignment-20261220T170532Z-d8cb16ceafb94f7b`.
No end-to-end reference trajectory has been verified.

Two additional checks used the 58 single-chain fits from the original
launcher sizes. Unmodified counts and likelihoods all matched. With the
temporary count-column allocation, 29 conditional control predictions
and two ATEs failed the numerical threshold. A separate run with a stable
occupied control probability in each temporary copy passed every check.
The original paper budgets and all stored posterior results are unchanged.

```bash
# The first command is expected to exit 1 and list 16 affected states.
python scripts/replay_reference.py --engine octave
python scripts/replay_reference.py --engine octave --stable-control
# Reads both recorded studies from the ledger without a running interpreter.
python scripts/control_precision.py
```

The paired verification lives in
`$CDP_HOME/comparisons/control-precision-20261220T174109Z-7585e26345b24761/report.md`.
Its inputs are the archived `octave_replay` and `octave_control` runs
in [evidence.yaml](evidence.yaml). For newly generated replays, point
`CDP_EVIDENCE` at a copy with those two entries updated. The largest
individual discrepancy is independently checked at 50 decimal digits.
Keep both the original failures and sensitivity checks.

## Replaying experiments

Run these only when new fits are wanted. They create new run IDs and
leave the archived evidence intact. Each study prints its comparison
index. Rebuild reports against new indices using a separate copy of
the study ledger. Do not replace the historical references. The short
grid and paired pilots overlap larger cohorts.

```bash
for cohort in scenario1 scenario1_mar scenario3 synthetic_binary synthetic_mar synthetic_continuous
do
    cdp run --config "configs/experiments/validation_${cohort}.yaml"
done
cdp run --config configs/experiments/thesis_sim7.yaml
cdp run --config configs/experiments/thesis_sim7_validated.yaml
cdp run --config configs/experiments/thesis_sim7_paper.yaml
for study in extended panel single_start conditional parent parent_panel paired sizes
do
    python scripts/run_followup.py "$study" --parallel-batches 2
done
cdp run --config configs/experiments/scenario3_treatment.yaml
cdp run --config configs/experiments/scenario3_treatment_panel.yaml
python scripts/run_followup.py launchers --parallel-batches 2
python scripts/run_followup.py sample_sizes --parallel-batches 2
python scripts/verify_resume.py
python scripts/verify_resume.py --abrupt --backend numba --new-leaf conditional
```

The two original-budget studies use the Numba assignment backend.
`sample_sizes` can use 20 fit workers with two parallel batches.
Use the paired-set reports after their six batches have all finished.
The paired scripts use the same implementation for both policies, with
the registered seed and a shared deletion mask within each pair.
The paper YAML files alone select the MATLAB policy and portable backend.

## Rebuilding reports without refitting

These commands read the named study records and produce fresh reports
under `$CDP_HOME/comparisons`. The default ledger is
`docs/evidence.yaml`. Set `CDP_EVIDENCE` to another YAML file when using
different study IDs. Each output prints its location. Later commands
read the IDs from the chosen ledger, never the most recently created
folder. To rebuild in a new store, put the new identifiers into a separate
ledger before running dependent commands.

```bash
python scripts/audit_reference.py
python scripts/validation_report.py
python scripts/score_imputations.py
python scripts/scenario3_diagnostic.py --treatment
python scripts/thesis_tables.py
python scripts/compare_policies.py
python scripts/compare_policies.py --all-sizes
python scripts/check_store.py --save
python scripts/effect_report.py
python scripts/study_summary.py
```

The comparison for the three original launcher sizes is
`$CDP_HOME/comparisons/policy-comparison-20261220T170841Z-94bb4774de2844cc/report.md`.
For the separate four-variable Sim-7 comparison with the printed
tables, see `$CDP_HOME/comparisons/thesis-tables-20261220T172214Z-3c6815aab0c748a5/report.md`.
Keep the Sim-7 and 84-variable Scenario 3 results separate.

The original profiles are in `$CDP_SCRATCH/profiles`. To check the
final package on the same 30 sweeps with fresh timing measurements, run

```bash
prof=$(mktemp -d "$CDP_SCRATCH/profile-repeat-XXXXXXXX")
for leaf in prior conditional
do
    python scripts/profile_sampler.py --repeats 5 --backend numpy --new-leaf "$leaf" \
        --output "$prof/numpy-$leaf" --reference "$CDP_SCRATCH/profiles/numpy-$leaf-verified"
    python scripts/profile_sampler.py --repeats 5 --backend numba --new-leaf "$leaf" \
        --output "$prof/numba-$leaf" --reference "$prof/numpy-$leaf"
done
```

## Multi-batch recovery

The follow-up launcher now saves the experiment plan and an assigned
batch ID for each case before dispatch. To resume a study, use the
printed study ID and keep the scientific settings unchanged. For
example, for an interrupted sample-size comparison the command is
`python scripts/run_followup.py sample_sizes --parallel-batches 2 --resume "$study_id"`.
Completed cases are skipped and unstarted cases retain their original
seeds. For an individual interrupted CLI batch, use `cdp resume BATCH_ID`.

The actual supplementary study lost its original process with status 143
at 17:58 UTC. All 20 active n=3000 runs were resumable. Their two latest
generations, last status files, event logs and the original launch log
are preserved in
`$CDP_HOME/comparisons/sample_sizes-20261220T164658Z-b3cffad3457f4aef/interruption`.
The two original batch IDs were
`batch-20261220T164659Z-154899380f5141c2` and
`batch-20261220T164659Z-60ea935a46eb49ed`. The recovery commands for this
older launch were

```bash
cdp resume batch-20261220T164659Z-154899380f5141c2
cdp resume batch-20261220T164659Z-60ea935a46eb49ed
study_id=sample_sizes-20261220T164658Z-b3cffad3457f4aef
python scripts/run_followup.py sample_sizes --parallel-batches 2 --resume "$study_id" \
    --recover-log "$CDP_HOME/comparisons/$study_id/interruption/sample-sizes.log"
```

Use `python scripts/verify_grid_recovery.py --jobs 10` to rerun the
independent continuation check from the older generation. It requires
34,300 sweeps across the 20 largest fits, so it is separate from the
ordinary test suite. Compare its new output ID using
`python scripts/verify_grid_recovery.py --compare REPLAY_ID`.
All 20 independent replays matched the completed runs exactly. The
archived comparison is
`$CDP_HOME/comparisons/grid-recovery-20261220T180225Z-be62087161f04106/report.md`.

## Next research step

The core assignment is complete. Preserve `$CDP_SCRATCH/logs/launchers.log`
and `$CDP_SCRATCH/logs/sample-sizes.log`, including their interruption
evidence. The two original-budget cohorts add up to 218 fits across 109
eligible pairs. All six corrected pilot fits reappeared exactly. Treat
these single-chain results as descriptive. Look at the independent
four-chain study for mixing and the fixed-state comparisons for the
effects of individual equations.

The next independent comparison requires a MATLAB installation with
Statistics and Machine Learning Toolbox. When available, run the pinned
source without the Octave allocation adapter and preserve both outputs.

```bash
python scripts/check_reference_runtime.py --engine matlab
python scripts/check_reference_runtime.py --engine matlab --assignments
```

Check all 23 parameter and effect fixtures and 26 allocation and
regression checks against the registered criteria. Investigate any
failures before running a matched end-to-end MATLAB study. These
fixtures alone cannot establish paper reproduction. The separate
scientific question is whether the lower-level partitions mix reliably
for 84 covariates. Any further sampler experiments should keep the
baseline and existing evidence intact and specify criteria in advance.
