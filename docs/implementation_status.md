# Implementation status

## Completed on 20 December 2026

CDP 0.1.0 is installed in the dedicated Python 3.12 environment. All
three workflows, in-memory fitting, persistent experiments, interrupted
run recovery, diagnostics and scientific checks have been exercised.
The [evidence index](validation.md#verification-and-report-locations)
lists the interactive page and the full study reports. The
[handoff](next_session.md) includes commands to verify the packaged
code and stored runs. The Python tree remains uncommitted.

The [full original-size grid](validation.md#all-original-sizes-at-the-original-sampling-budget)
completed 218 fits under two Python policies with no failed final
statuses. The [separate four-chain study](validation.md#combined-6000-sweep-results)
passed its five synthetic bias screens. Eight of ten Scenario 3 ATEs
had diagnostic warnings. Keep the original sampler and all optional
mixing experiments separate when reporting conclusions. Direct MATLAB
parity, general convergence and paper-level reproduction remain open.

## Reference inspection, 2026-12-20 UTC

The Python tree started empty on main without a commit. The external reference
is a clean, detached checkout of bf375b7f8d2eeb2d262246a67f4f1b4fdc77d059.
Inspected 59 MATLAB files including the differences between binary, MAR and
continuous code paths, all seven attribute files and the simulation layouts.
Read Chapter 4 (PDF pp. 61–103, printed pp. 43–85) of Adi Lin's thesis.
The thesis PDF SHA-256 is a300e45de6dc24febded93a146b59ed86a8d7d88065348bd69595c8c9f9187f3.
No matlab or octave on PATH or MATLAB install in the usual /opt or /usr/local locations.
Disk before installation: home soft quota headroom 6.11 GiB, scratch 396 GiB,
data 1.3 TiB. No existing CDP environment, cache, run store or scratch project.

See [mathematics](mathematics.md), [audit](scientific_audit.md),
[validation](validation.md), [reading saved results](results.md),
[mapping](matlab_mapping.md) and
[next session](next_session.md) for evidence and interpretation.

## Foundation and sampler

Created the dedicated 3.12.16 environment and installed the editable package.
Validation protocol v1 was archived in references/protocol-v1.md before coding
the model, SHA-256 293826eaf989644847cce8cd697a3a0f697a7f0af0e43f6f7f41e2a5f4395a8a.
The 70 source arrays and seven schema files match the Git blobs. The 69 valid
datasets have separate fitting inputs. The only rejected file has 256 complete
rows and a final row of 82 fields (86 expected). Original SHA-256
bed5182a560d93dcb39ab7b3348edf2438c5acecea5e9a18f78db4fe1675a993.

Implemented preprocessing, nested counts and transitions, prior and posterior
draws, MAR and effects. Forty initial unit tests passed. A first continuous
contrast test caught missing list-to-array conversion. Fixed at the boundary.
Exploratory five-sweep checks on one dataset per scenario completed with both
policies. These are execution checks only.

The in-memory API and compact save/load format are working. Forty-nine initial
tests passed, including interrupted second chains, exact MAR state restoration,
fallback from a corrupt latest checkpoint, rejection when both generations
are unusable and rejection on changed input or config. The first interactive
summary exercise exposed a missing required ArviZ tail probability. Explicit
5% and 95% quantiles resolve that error.

## Persistent runs, testing and performance

The CLI now prepares data, plans batches, executes independent fits in
processes, resumes, reports and compares saved runs. RNG streams for Gibbs,
predictive draws and common prior integration are independent within each
chain. The package stores synchronized slot arrays in the last two valid
checkpoint generations per chain. In a CLI process test, terminating a MAR
fit during its second chain and resuming gave six arrays identical to an
uninterrupted fit. See the recovery verification in the comparison store.

The three example workflows and all 24 registered validation fits completed.
The 154-partition oracle and the separate joint law check with missing X
passed. A first profile attributed 87–97% of measured sampler time to
allocation. An optional Numba backend compiles the same transition functions.
All 17 compared arrays on 30-sweep benchmarks were bit-identical. The new
MH option uses a symmetric proposal fixed by the current design matrix.
The validated default preserves the isotropic random walk.

Added explicit redaction before converting masked data to floats, a test
for successive missing coordinates and a MATLAB source comparison for
single-subject continuous leaves. The latter affects only the MATLAB policy.
The initial matched comparison is retained separately. Extended, single
start and additional panel studies are tracked by their own indices.

## Extended validation

The independent protocols are archived outside the checkout. All 160
scientific fits in the primary report completed. The longer panel has 105
fits using disjoint replicate IDs within each workflow. All five bias
screens on the fresh synthetic replicates passed. Eight of ten high-dimensional
original ATE series still had ESS or R-hat warnings. The joint Gaussian
partition check passed with both priors, mixed X and non-default parameters.

Both compiled proposal modes matched 17 saved arrays per workflow. SIGTERM
on the portable kernel and SIGKILL on the compiled conditional kernel
during the second MAR chain both recovered exactly. The 109 short
all-size checks completed and the invalid original was excluded. Separate
single-chain comparisons at the three launcher sizes use both policies.
See [evidence](evidence.yaml) for identities. No direct MATLAB run is
available. Preserve the initial and later registrations and results.

## Scenario 3 sensitivity and release checks

An opt-in Gaussian parent update was motivated by persistent disagreement
on the 84-covariate datasets. Conditional enumeration of treatment
groupings checked the endpoints. An additional opt-in treatment update
uses Pólya–Gamma variables and exact normal integration within an outcome
cluster. It passed the mixed-X quadrature, binary joint law, imputation,
conditional assignment and restoration checks. Both updates default to
off. The first three comparisons showed two treatment count changes
without the second move and 137 with it. One dataset contributed 122 of
the latter. The registered decision rule qualified the seven additional
datasets. A separate conditional check examines covariate grouping.
Neither sensitivity changes the original benchmark settings.

The independent diagnostic calibration compared four stationary chains
to analytical autocorrelation sums. All prespecified checks passed.
Experiment planning now resolves all input records before creating fits.
A failed lookup retains a planning log and report. Parallel interruption
testing exposed workers that could keep starting queued jobs. Workers now
receive a shared stop request before executor shutdown. The two-worker
test checks that queued and interrupted jobs resume identically and that
completed jobs are skipped. Logs are in `$CDP_SCRATCH/logs`, including
`parallel-signal-before.log` and `parallel-batch-resume.log`.

## Reference checks and matched experimental budgets

GNU Octave 8.4.0 and statistics 1.6.3 were unpacked under scratch to
run 14 reference functions. A strict fixture set passed 20/23 checks
twice. The two effect functions failed to grow a matrix with no columns.
A temporary allocation-only change passed all 23 checks, and the separate
assignment and logistic fixtures passed all 26 checks unchanged. See
[the scientific audit](scientific_audit.md) for measurements and
[the handoff](next_session.md) for exact commands and archived failures.

Both Python policies completed all 58 eligible launcher fits, including
the 18 n=1000 Scenario 3 runs. The separate Sim-7 table comparison used
20 additional fits at the original budget. The 84-covariate scenario
is distinct from the four-covariate design in Table 4.5. Original
experiment IDs in [the ledger](evidence.yaml) remain unchanged. The
registered additional-size study complements the launcher sizes with 160
further fits. The same source dataset exclusion applies to each policy.

The offline effect report can display raw retained effect draws by chain,
paired medians and credible intervals, per-replicate warnings and links
to run diagnostics. The first report with 163 fits was tested in Chromium
at desktop and mobile sizes. In a separate scratch store, the primary,
policy, imputation and partition reports regenerated byte-identically.
The runtime report initially rejected a symlinked reference path. It now
resolves that path before comparing the source files and reproduces all
three files of the original runtime report. No source file in the
pinned MATLAB tree was changed.

## Numerical replay on the 58 fitted states

Two supplementary protocols are [fixed-state replay](reference_replay_protocol.md)
and [control probabilities](control_probability_protocol.md). The original
launcher results remain fixed. Octave matched all occupied counts and
likelihoods. Subtraction of near-certain treatment probabilities from
one produced 29 discrepancies in 116,000 conditional predictions
and two discrepancies in 98 marginal effects. A direct sum at 50
decimal digits confirmed Python's result for the largest discrepancy.
Using negative logits in temporary Octave copies matched all outputs
without widening tolerances. The original failed comparisons, both
drivers and hashes remain in the external store. The procedure quantified
the changes from division and the use of fitted counts separately.
See [the audit](scientific_audit.md#fixed-state-replay-on-the-original-datasets).

## Release checks

The final regression suite includes the fixed-state comparisons,
sparse predictive labels, loss of control mass, duplicate batch
membership and invalid coverage. All 205 tests passed with optional
extensions. A fresh installation of the unchanged core wheel ran
the three examples and passed 192 tests with 13 optional skips.
The wheel has 41 Python modules. All are byte-identical to the
source. The [test results](validation.md#installation-and-test-evidence)
identify logs and build fingerprints.

## Interrupted supplementary experiment

On 20 December at 17:58 UTC the sample-size study process exited with
status 143. Its two batches had 20 running fits and 20 queued. The
cause of the signal was not established. The previous two checkpoint
generations per active chain, input identities, event logs and last status
files are preserved under the supplementary study's `interruption/`
directory. Both batches resumed under their original IDs starting at
18:00 UTC. All 40 fits completed. Both saved prefixes matched the final
outputs, covering 167,700 pre-interruption sweeps and 1,297 retained
effect evaluations. Both n=250 ID 1 fits also reproduced the six arrays
of the earlier matched pilot.

The study launcher formerly wrote its index only after every component
batch finished. The [launcher](../scripts/run_followup.py) now records
its plan and each assigned batch before execution. It can reconstruct
the original assignments from the preserved log, skip completed batches,
resume pending work and start unassigned cases. The [study tests](../tests/integration/test_study_recovery.py)
cover interruption, queued work, re-entry, changed plans and duplicate
assignments. No change to the package or statistical kernels was needed.
See [recovery commands](next_session.md#multi-batch-recovery).

The separate recovery experiment replayed 34,300 sweeps from the older
checkpoints. All 20 terminal states and random streams matched. The
[measurements](validation.md#recovery-of-the-largest-experiments)
also distinguish resumed run time from the cost of verification.

## Final accounting

The study index accounts for 537 unique run IDs, 54.05 summed hours
and a maximum worker peak RSS of 382.6 MiB. The store also contains 18
example and recovery fits. The integrity check verified 555 runs in
77 batches, including the two generations for every chain. No pending
batches were found. The interactive results include 353 fits. All
retained values in the page matched the stored effect arrays.

Measured sizes at completion were 1.2 GiB in persistent storage,
787 MiB for the environment, 1.5 GiB for the cache and 841 MiB in the
scratch project. These are separate disk usage readings. Files may
share hard links. The checkout used 1.2 MiB after moving development
caches to scratch. The workstation environment also directs new
Python bytecode, Ruff and pytest caches there by default.
Home quota usage was 18,967 of 25,600 MiB at the soft limit. Free
space remained about 394 GiB on scratch and 1.3 TiB on data.
