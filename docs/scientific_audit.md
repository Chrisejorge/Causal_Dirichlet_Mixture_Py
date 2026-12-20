# Scientific audit

The reference is [Lin et al., ACM TIST 2020](https://doi.org/10.1145/3379500),
the [pinned MATLAB source](https://github.com/Chrisejorge/Causal_Dirichlet_Mixture/tree/bf375b7f8d2eeb2d262246a67f4f1b4fdc77d059),
and [Lin's thesis, Chapter 4](https://opus.lib.uts.edu.au/bitstream/10453/147357/2/02whole.pdf#page=61).
The [UTS journal record](https://opus.lib.uts.edu.au/handle/10453/143237)
provides the bibliographic metadata. Both the publisher and UTS returned
HTTP 403 for the journal PDF on a second check on 20 December 2026.
Equation references here are to the thesis.
The following decisions were recorded before fitting any Python model.

* **Predictive weights.** In effect/compute_effect_binary.m:229–301 and
  compute_effect_continuous.m:223–295, lines 264 and 258 multiply a leaf
  count by its parent denominator. Integrating over X should give mass one
  within each treatment cluster. Only division does so. The loops also use
  simulated counts and M, omit unsampled fitted clusters and include new
  simulated ones alongside a second prior term. Eq. 4.25 uses counts from
  the fitted subjects. Use all fitted paths and integrate the new branches
  once. Sample fresh prior X parameters per predictive observation so new
  draws are independent conditional on the fit. Preserve an alternative that
  groups by simulated path and uses the executable weighting.
* **Missing X.** missing/update_missing.m:21–40 uses positive response
  probabilities even for observed Y=0. Lines 21–69 and thesis §4.3.4 omit
  p(T|X), in conflict with the joint density in Eq. 4.8. MATLAB also holds
  the design stale within a sweep. Use both observed likelihoods and update
  coordinates sequentially. scen1_BinaryOutcome_WithMAR.m:24–75,104–131,
  165–220 uses hidden X in scaling, clustering, empirical priors and first
  sweep. Restrict access to complete data to mask generation and an explicit
  synthetic reference experiment. Always mask actual user inputs first.
  The historical deletion mechanism uses predictors that can themselves be
  missing. Its name MAR does not prove ignorability for every joint pattern.
* **Gaussian outcome.** parameters/update_sigma2s_betas.m:10–16 and
  Eq. 4.11 mix the integrated variance update under a scaled prior with
  an unscaled covariance draw. Equations 4.8 and pp. 55–56 and continuous
  auxiliary draws specify independent priors. Default to the two full
  conditionals for that joint prior. Also support a coherent conjugate
  scaled prior with conditional covariance multiplied by the variance.
  Retain the hybrid draw for source comparison.
* **Assignments.** clusters/update_cluster_binary.m:47–129,254–545 and
  continuous counterpart discard an emptied singleton before proposing m
  fresh values. [Neal (2000), Algorithm 8](https://glizen.com/radfordneal/mixmc.abstract.html)
  conditions one proposal on the old value. Retain the entire suffix from
  the highest emptied node in one slot for that parent. The m candidates
  in each new branch are paired suffixes, consistent with the MATLAB weights
  and Eq. 4.9. A Cartesian product with the same masses would overcount.
* **Hyperparameters.** concentration/update_alpha_theta.m:7 hardcodes 1
  in the mixture probability where Eq. 4.17 uses the rate. At the original
  rate one this agrees. update_alpha_psi and update_alpha_omega implement
  the correct grouped updates. Eq. 4.14 misprints the Beta totals. Follow
  parameters/update_binarycovs_params.m:19–22, successes and failures
  within one leaf. The continuous covariate formulas agree with Eqs. 4.15–16
  for non-singletons. A one-row exception found during testing is below.
* **Stability.** utilities/logbernpdf.m and logistic MH add eps to
  probabilities. Use stable signed log-sigmoid and log-sum-exp calculations,
  with a diagnostic comparison for the tail distortion. Empirical regression
  priors are data-dependent. A finite ridge fallback is needed if logistic
  MLEs are ill-defined. Never use population simulation targets in inference.
* **Reference boundary.** A Python source-policy comparison cannot certify
  MATLAB numerical parity. Random generators, solvers, label order and
  library implementations differ. Statistical testing and matched comparisons
  are documented separately from reproduction.

## Controlled comparisons and evidence

Run `python scripts/audit_reference.py` after `cdp prepare-data`. The recorded
results are in `comparisons/audit-20261220T154101Z-d70756477f274926/controlled.json`
under CDP_HOME. The following comparisons isolate specific choices. The
equations in [mathematics](mathematics.md) give the joint prior and update
rules. File references below are relative to the pinned MATLAB tree.

### Prediction

For one leaf with two cases and unit concentration the new component gets
1/3. The occupied component gets 2/3 under the probability law, or 6 in the
executable expression. Densities 0.6 and 0.3 then give 0.5 and 3.7. In
general, multiplication inflates the occupied part by the square of its
parent denominator. Normalizing at the outer level cannot repair the
different factors on different branches or the changed relative prior mass.

The two-root example uses one occupied child and leaf each. At fixed X,T,
let the occupied X densities be 0.6, 0.2 and the base density 0.3.
Let propensities be 0.8, 0.3, 0.5 and outcome risks 0.9, 0.1, 0.5 including
the base. Unit concentrations give these normalized predicted risks.

| Counts | Divide | Multiply |
|---|---:|---:|
| Fitted (2,1) | 0.732558 | 0.857282 |
| Illustrative new sample (4,5) | 0.716102 | 0.740077 |

The simulated-count comparison holds component parameters fixed. The full
source policy also includes simulated new paths. Lines 25–166 in the binary
effect function share new draws within each sampled path. For ten predictive
Bernoulli trials with a uniform Beta base, sharing one probability increases
the variance of their mean from 0.025 to 0.100 by the law of total variance.
Across 50,000 groups with seed 1647 these measured 0.024932 and 0.100377.
Independent predictive replicates reduce integration variance for a fixed
fit. Tests in `tests/unit/test_effects.py` independently reconstruct multi-root
weights, base predictions, sampling frequencies and both contrasts. Lines
303–304 of compute_effect_binary.m correctly take a ratio of means. The
registered example gives RR 2, whereas the mean individual ratio is 2.75.

### Imputation and initialization

For Y=0, T=1 and a Bernoulli prior probability of 0.4, let outcome risks be
0.2, 0.8 and treatment probabilities 0.25, 0.75 at X=0,1. The full masses
are 0.12 and 0.06. The conditional probability of X=1 is 1/3. Omitting the
treatment likelihood gives 1/7. Also substituting Y=1 gives 8/11.
With standard normal X, treatment logit 1.25X and outcome logit −0.5X,
quadrature gives posterior mean 0.641259 with T and 0.236044 without T.
For two missing binary entries with independent fair leaf probabilities,
Y=1 and additive logit coefficients log(3), changing the first entry from
0 to 1 shifts the probability for the second from 0.600000 to 0.545455.
An explicit uniform of 0.57 distinguishes the two updates in
`tests/unit/test_data.py`. The statistical suite checks both continuous
imputation and an entire joint posterior with an unknown binary value.

On scen1_n100_run_ID1 the generated mask with seed 5866594999362367942
deletes 84 of 400 entries. Observed-only continuous centers were −0.136770
and 1.137707. Complete-data centers were −0.184354 and 0.986233. The L2
differences in empirical outcome and treatment prior centers were 0.299345
and 1.487231. Replacing every hidden value by −7712 preserved the validated
checksum. The unit tests also change hidden values to infinity and verify
identical sampled effects and imputation totals. Only a deliberately
simulated Scenario 1 MAR comparison can initialize on the complete array.
The public API honors genuine masks in both policies. A continuous-outcome
MAR comparison has no source counterpart. Use the validated policy for it.

The pattern with **only X2 missing** illustrates the limitation of the
source deletion mechanism. At X1=0 and Y=1, hold T and the continuous
covariates fixed. The probabilities of deleting X2 and observing X3 remain
fixed. The product of the probabilities of observing X1 and X4 is
$\operatorname{expit}(1-X_2)\operatorname{expit}(0.9+X_2)$,
equal to 0.519746 for X2=0 and 0.434946 for X2=1. The probability of that
pattern depends on a hidden value. Conditional MAR for each variable given
all the others does not ensure ignorability of the joint pattern. The
original benchmark preserves the rules. The independent MAR generator
only uses T and Y. The descriptive imputation differences in
[validation](validation.md) cannot be attributed solely to this mechanism.

### Gaussian regression and one-row leaves

With design (1,1)ᵀ, responses (1,3), prior center zero and coefficient
variance four, evaluating the independent conditional at noise variance four
gives mean and variance 4/3. The coherent scaled prior gives mean and
variance 16/9. The source uses the scaled mean with variance 4/9, drawing
the noise independently from the integrated IG(2,22/9). More generally it
omits the factor of the sampled noise variance in the scaled conditional.
See `tests/unit/test_distributions.py` and the independent joint quadrature
in `tests/statistical/test_stationarity.py`.

The second audit found an additional singleton effect. When there is only
one subject, [MATLAB mean](https://www.mathworks.com/help/matlab/ref/double.mean.html)
reduces a row vector across covariates. In parameters/update_covs_variance.m:16–19
the scalar scale produces a single chi-square draw in utilities/sinvchi2rand.m.
Line 24 of parameters/update_continuouscovs_params.m broadcasts it to all
columns. Line 9 of parameters/update_covs_mean.m also uses the shared center,
then samples separate means. The conditional independence model instead
requires each coordinate's value and a separate variance draw. With X=(1,3)
and default hyperparameters the validated centers are (2/3,2) and the
variance numerators are (7/3,5). The source center is 4/3 and numerator
10/3. Seed 123 gives variances (2.982039,0.785187) versus (4.260056,4.260056).
`test_continuous_singleton` checks both the variance and conditional mean
draws. Binary leaves explicitly use sum along dimension one and avoid this issue.

### Assignments, concentration and stability

With one auxiliary, a removed singleton at the root must offer the former
theta, psi and omega as a paired candidate. For seed 123 the reference
policy retained zero of these three old parameters, the validated policy
retained all three. Reassignment is still stochastic. Tests in
`tests/unit/test_clusters.py` exercise all three removal depths and the
four branch masses. The small-partition and joint oracles assess the
resulting transition against integrated probabilities.

At n=2, k=2, shape 1, rate 2 and auxiliary value exp(−1), the probability
of the larger root shape is 1/4 with the specified rate and 1/3 with the
hardcoded one. Both agree at the default rate. For Y=0 and logit 1000,
the correct log probability is approximately −1000. Adding machine epsilon
instead gives −36.043653. Likelihood and tail cases are tested in
`test_distributions.py`, `test_clusters.py` and `test_effects.py`. In
either policy use normalized log weights for allocation and prediction,
stable linear solves and finite empirical centers. The source policy emulates
its epsilon terms in fitting without deliberately reproducing floating-point
overflow or invalid array indexing.

## Matched policy results

Use `python scripts/run_followup.py paired --parallel-batches 2`. The
recorded IDs for both rounds are in [evidence.yaml](evidence.yaml). Each
pair uses replicate 1, identical model and deletion seeds, a single chain,
10,000 sweeps and the 81-effect schedule. The MAR mask hides 70 entries.
The earlier source implementation used independent one-row leaf updates.
All validated medians repeated across the two rounds.

| Workflow | Measure | Validated median | Source median | Source before singleton fix | Validated bulk ESS | Source bulk ESS |
|---|---|---:|---:|---:|---:|---:|
| Scenario 1, n=100 | RD | 0.2481 | 0.1859 | 0.1529 | 61.54 | 3.89 |
| Scenario 1, n=100 | RR | 2.1794 | 1.8887 | 1.7773 | 49.16 | 4.96 |
| Scenario 1 MAR, n=100 | RD | 0.2066 | 0.1730 | 0.1492 | 14.31 | 5.11 |
| Scenario 1 MAR, n=100 | RR | 1.8656 | 1.7719 | 1.7575 | 13.29 | 35.01 |
| Scenario 3, n=250 | ATE | 2.2955 | 1.7098 | 2.3151 | 48.63 | 25.79 |

Both policy changes and changes in random number consumption can cause the
chains to diverge. These values quantify observed sensitivity on these runs.
They cannot isolate population bias due to a single correction. In particular,
81 draws preclude a well-resolved posterior, and one chain has no between-chain
R-hat. Use the analytic fixtures for attribution.

The [all-size comparison](validation.md#all-original-sizes-at-the-original-sampling-budget)
extends this pilot to 109 eligible pairs at the same computational budget.
All six overlapping fits repeated exactly. At n=1,000, the average
absolute within-pair change in RR was 0.0224 for complete X and 0.1508
for the missing-data workflow. In the n=3,000 continuous-outcome case
the two average ATEs differed by only 0.0023, but the average interval
widths were 0.5198 and 0.2925. The differences combine algorithmic
choices, individual samples and Monte Carlo variation.

## Remaining comparison boundaries

* Both policies use the same stable log-domain numerical infrastructure,
  parameter slots, independent PCG64 streams, SciPy regression and k-means
  solvers. K-means handles duplicate rows and empty parents explicitly.
  The code records a ridge fallback when an unpenalized logistic fit fails
  or is judged separated. The scaled Gaussian option is opt-in. Its prior
  and every parameter draw use the same scaling.
* MATLAB records its log likelihood before missing-value updates
  (scen1_BinaryOutcome_WithMAR.m:202,219). Python records a synchronized
  completed-data log likelihood at the end of each sweep. Trace summaries
  discard the first burn_in full sweeps, whereas the MATLAB concentration
  medians include the sweep numbered BURN_IN. Explicit effect_start preserves
  that inclusive boundary for the original effect estimates.
* MATLAB's compute_psi_rd_stats.m and compute_psi_rr_stats.m use strict
  coverage and [midpoint quantiles](https://www.mathworks.com/help/matlab/ref/quantile.html).
  The comparison uses NumPy's Hazen method. Validated intervals use linear
  interpolation and inclusive coverage. For draws 1 through 5, a central
  50% interval is [1.75,4.25] versus [2,4]. The difference vanishes with
  increasing sample resolution for smooth distributions.
* The executable weight policy preserves the simulated counts and
  multiplication, using the stable conditional equations. The validated
  linear prior expectation is exact by linearity and avoids unnecessary
  prior draws. Both prior treatments still use Monte Carlo for logistic
  treatment probabilities. The comparison remains a Python reconstruction.
  No installed MATLAB runtime, matched MATLAB fixtures or precomputed
  reference posterior trajectories were available.

## Population targets and the supplied files

The scoring targets are fixed at RR 1.5, RD 0.13 and ATE 1.503 as in
the workflow scripts. The printed Sim-1 design in [Chapter 4, p. 68](https://opus.lib.uts.edu.au/bitstream/10453/147357/2/02whole.pdf#page=86)
and [Roy et al., Scenario 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7568223/)
gives a logistic probability for X2 conditional on X1. Substituting the
two conditional normal equations into the outcome logit leaves mean
−1 + 0.78t − 0.10X1 − 1.05X2 and variance 1 + 0.65². Integrating the
result over one standard normal and summing over the four binary pairs
agrees with 48-node quadrature over each of the two original normal errors
to within 1e-8. The resulting RD rounds to 0.12 at two decimals, different
from the reported 0.13.

The pooled data provide a clue. Among the 14,000 rows of the 40 Scenario 1
files, X2=1 occurs in 3,276/11,136 rows at X1=0 and 1,436/2,864 at X1=1.
The printed probabilities are 0.5744 and 0.6225. The observed rates 0.2942
and 0.5014 motivated the post hoc hypothesis that the linear probabilities
0.3 and 0.5 were used directly. We cannot confirm the generator from the
repository. The third row below evaluates the printed outcome formula on
the original unstandardized covariates, with no regression fitting.

| Calculation | Control | Treated | RD | RR |
|---|---:|---:|---:|---:|
| Printed Sim-1 equations | 0.22267 | 0.34391 | 0.12124 | 1.54448 |
| Direct-probability hypothesis | 0.25935 | 0.38976 | 0.13041 | 1.50285 |
| Printed outcome law averaged over supplied X | 0.25869 | 0.38937 | 0.13069 | 1.50519 |

For [Sim-7, p. 77](https://opus.lib.uts.edu.au/bitstream/10453/147357/2/02whole.pdf#page=95),
the weight of the first Gaussian component simplifies to expit(6−12X1).
Its expectation under X1 standard normal is 0.68949443. The treatment
slopes are 2 and 0.4, giving 0.4 + 1.6 × 0.68949443 = 1.50319109.
The equation describes four continuous covariates. The 84-column
covariate matrices in Scenario 3 have a different schema. The Sim-7
experiment is separately identified as synthetic. Neither these calculations
nor the empirical rates change input values, fitting priors or scoring targets.

## Optional mixing transitions

Neither the conditional leaf proposal nor the Gaussian parent move is part
of the pinned MATLAB sampler. The validated policy defaults to prior draws
and individual assignments. The earlier proposal and block-move protocols
are archived as `references/protocol-conditional.md` and
`references/protocol-block.md`. See the [derivations](mathematics.md),
[multi-observation checks](validation.md) and
`tests/unit/test_parent_move.py`. The parent move integrates the outcome
coefficients conditional on candidate variances and changes the outcome
parent of an entire treatment cluster. Its state update occurs immediately
before redrawing the regression parameters, with no use of stale coefficients.
The Gaussian posterior check exercises both the enabled and disabled paths.
Do not interpret an easier-to-sample ATE as evidence that covariate and
treatment clusters have converged.

The optional treatment move uses a Pólya–Gamma augmentation, described in
[the derivation](mathematics.md). It changes the assignment of one whole
covariate leaf within a fixed outcome parent. The update is off by default
and unavailable under the MATLAB policy. See
`tests/unit/test_treatment_move.py`, `tests/statistical/test_partition_oracle.py`
and the separate sensitivity study in [validation](validation.md).

## Executable reference checks under GNU Octave

No MATLAB runtime was available. GNU Octave 8.4.0 with statistics 1.6.3
ran [ten selected functions](../scripts/reference_fixtures.m) after the
independent derivations. These are controlled function calls, without
fitting entire chains in the interpreter. The [driver](../scripts/check_reference_runtime.py)
records the actual paths loaded, interpreter hash, fixture, standard
output, observed values and tolerances. The original source hashes of
all 59 files were unchanged before and after every attempt.

Two strict runs passed 20 of the 23 protocol checks each, including the
Python and analytic checks. In Octave the assignment to a single linear
index of the empty count matrix in compute_effect_binary.m:40,64 and
compute_effect_continuous.m:39,63 failed for two occupied roots. This
blocked RD, RR and ATE. We cannot infer whether MATLAB would fail there.
A separately registered run changed only the allocation from
`zeros(k_mc,0)` to `zeros(k_mc,1)` in two temporary copies. All 23 checks
passed. Every numerical output available in the strict runs matched
exactly across all three attempts, including the stochastic summaries.

In a two-root example each root has one treatment group, one leaf and
identical X density. With negligible concentrations, the treatment-group
fraction tends to one. For root size u the executable multiplication
contributes another factor of u², while division contributes one. Thus
the root weight before the treatment likelihood scales as u³ or u. The
predictive sample had 45 and 35 observations, from fitted counts 3 and 2.
Replaying the same counts isolates the operation from the sampling effect.

| Computation | RD | RR | Continuous ATE |
|---|---:|---:|---:|
| Octave with preallocation, simulated counts | 0.53057018 | 2.63535967 | 2.71944034 |
| Python multiplication, same counts | 0.53057018 | 2.63535967 | 2.71944034 |
| Python division, same counts | 0.48598941 | 2.40350389 | 2.67236399 |
| Validated division, fitted counts | 0.50000000 | 2.47058824 | 2.70000000 |

The largest absolute difference between the first two rows before
rounding was below 4×10⁻¹⁵. These results isolate the two-path example.
For the general case use the nested fractions in [mathematics](mathematics.md).

| Unmodified function check | Observed | Reference calculation |
|---|---|---|
| Binary and continuous log likelihood | −17.721249 and −22.293023 | Both agree with Python within 1e−10 |
| RD and RR summaries, target 2.5 | Median 40.5, SD 23.237900, width 76, uncovered | Strict comparison at the lower endpoint |
| 100,000 binary imputations per outcome | Both 0.72795, zero pairwise differences | Source 8/11 for both. Full conditional 1/3 for Y=0 in the example above |
| 12,000 Gaussian updates | Coefficient mean 1.77561, variance 0.43706, mean precision 0.81184 | Source 16/9, 4/9, 9/11 |
| 5,000 singleton updates | All variance pairs identical, mean precision 0.91709 | Source 0.9. The validated model draws per column |
| 50,000 root concentration steps at rate 2 | Mean 0.87221 | Source quadrature 0.87161, corrected 0.83297 |

The evidence is under
`$CDP_HOME/comparisons/runtime-20261220T170130Z-fc70942230f24a97/report.md`.
The [runtime report](../scripts/runtime_report.py) verifies all three
attempts including the failures and the two source substitutions.
See [the handoff](next_session.md) for replay commands. This leaves
MATLAB-specific execution, initialization and trajectory parity unverified.

### Direct assignment and regression checks

The [second set of fixtures](../scripts/assignment_fixtures.m) used
the two unmodified cluster update functions, update_beta_coeff_bern
and update_gamma_coeff. All **26 checks passed**. The independent
[assessment](../scripts/assignment_checks.py) is stored with the
raw proposals, uniforms, returned vectors, counts, source hashes
and function paths in
`$CDP_HOME/comparisons/octave-assignment-20261220T170532Z-d8cb16ceafb94f7b/`.

For two subjects with nearly equal likelihoods and concentrations
(1/3, 1/2, 1), after the first move the last subject sees one other
occupant. The probability of a new root is 1/4. The chance of the
existing root and a new child is (3/4)(1/3)=1/4. Splitting the remaining
half equally between a new and an existing leaf gives four equal masses.
Here are counts in 4,000 sweeps from the same starting state per row.
Each Python policy was run separately. The policies returned identical
counts in this limiting case. All returned label and parameter counts
agreed. The largest absolute frequency error was 0.0145, below 0.035.

| Outcome | Computation | Same path | New omega | New psi | New theta |
|---|---|---:|---:|---:|---:|
| Binary | GNU Octave | 962 | 1011 | 1049 | 978 |
| Binary | Each Python policy | 962 | 1028 | 996 | 1014 |
| Continuous | GNU Octave | 989 | 993 | 995 | 1023 |
| Continuous | Each Python policy | 1017 | 1021 | 1020 | 942 |

A second test started with two separate singletons at each depth in turn
and one auxiliary. At the forced split, the original functions and Python
source policy preserved only the unaffected ancestors. For example, a
treatment split kept beta but lost both marked gamma and pi sets. The
validated transition retained all marked parameters across both subjects
at all three depths. This distinguishes the kernels even when their
marginal frequencies look similar. See
[the regression checks](../tests/regression/test_reference_fixtures.py).

The unmodified logistic functions accepted 221 of 256 outcome proposals
and 234 of 256 treatment proposals. Replaying their proposals and uniforms
through the analytical likelihood ratio and each Python policy gave zero
disagreements across the 512 decisions. All accepted and rejected vectors
matched at 1e−12. The replay fixes draws within a step and makes no claim
about agreement between random streams.

## Fixed-state replay on the original datasets

The [replay protocol](reference_replay_protocol.md) was archived after the
small fixtures and launcher experiment, before computing these predictions.
Use [replay_reference.py](../scripts/replay_reference.py) and
[replay_state.m](../scripts/replay_state.m). Each of the 58 final
checkpoints at iteration 10,000 provided a fitted partition with all
parameters. The replay verified the prior draw hashes, reconstructed each
completed covariate matrix using the last imputations, and converted global
Python slots to one-based local labels in lexicographic order. The original
computeclusnum.m and computenuminclus.m counts matched every occupied group.
Both original likelihood functions agreed with all 58 final log likelihoods.
The largest absolute difference was 2.91×10⁻¹¹. MAR replay uses the same
post-imputation state on both sides.

Octave generated 1,000 new predictive X per state. These draws had to be
identical **within** each numerical comparison. The Octave samples were
generated independently of the predictive samples saved in Python.
Temporary effect copies used the count-column allocation described above.
The export command appended after the numerical calculation records
simulated X, labels, counts, path parameters and per-treatment numerators
and denominators. The sampled counts of occupied groups differed from
the fitted counts at one or more levels in 55 of the 58 states. The
simulation included more occupied outcome groups in 34 states.

### A rounding discrepancy in the control prediction

The first run matched all predictions and effects in **42 of 58** states.
All 40 binary cases passed. Across 18 continuous cases, 16 had one or
more conditional discrepancies. All 29 discrepancies were in the control
column. This failed the original numerical criterion. See
`$CDP_HOME/comparisons/octave-replay-20261220T173549Z-7407b91d559e49ca/` for all
cases, including raw interpreter outputs, failure messages and the driver.

For logit u, the source computes $1-1/(1+e^{-u})$ in
effect/compute_effect_continuous.m:266–273 and compute_effect_binary.m:272–279.
In double precision $1+e^{-u}$ can round to one at large positive u.
The correct probability is still positive. In the CDP ratio it is the
product with a covariate density that matters. That density can be much
larger than those of other groups. Python uses the log sigmoid of −u
for both policies in [the conditional calculation](../src/cdp/effects/integration.py).

The [follow-up protocol](control_probability_protocol.md) changed **only**
the occupied control probability in temporary copies to
`expit(-(X_matrix_mc * tmpcoeff'))`. The prior complement still used
subtraction. All draws, path parameters, counts, treated numerators
and treated denominators matched bit for bit across the two interpreter
runs. Both attempts used the original tolerances of 1e−9 absolute plus
1e−8 relative. Each includes 58,000 controls, 58,000 treated predictions,
40 risk differences, 40 relative risks and 18 continuous effects.

| Source calculation in Octave | Failed predictions | Max absolute difference | Failed effects | Max absolute difference |
|---|---:|---:|---:|---:|
| Subtraction | 29 | 0.53079767 | 2 | 0.000530799 |
| Negative logit | 0 | 2.06×10⁻¹³ | 0 | 7.99×10⁻¹⁵ |

The worst example was predictive row 750 (one-based), Scenario 3 ID 3,
validated fit `run-20261220T160435Z-ac199a9829174db3`. The first
treatment group in the first outcome cluster had logit 53.9426684,
with control probability 3.74108×10⁻²⁴. Subtraction gave zero.
Using [50-digit arithmetic and direct products](../scripts/control_precision.py),
that component carried 99.685685% of the normalized control weight.
With the original multiplication and simulated counts, independent
summation gave −4.10057699352792. Python agreed to 3.2×10⁻¹⁴.
Subtraction gave −3.56977932237796. Averaging over 1,000 covariate
draws attenuated the effect on ATE. The evidence is in
`$CDP_HOME/comparisons/control-precision-20261220T174109Z-7585e26345b24761/verification.json`.
[The regression test](../tests/regression/test_saved_state_replay.py)
also constructs an example in which this rounding loses two thirds
of the control weight. No changes to fitting or previously stored
results were needed.

### Separating the two weight changes

Using the same simulated X and prior expectations, we first replaced
multiplication by division in the Python replay, leaving the sampled
paths unchanged. We then switched to the fitted partition and fitted
counts, keeping division. The table shows **mean absolute changes**
in the contrast, computed within states before averaging. Column
headings identify the fit that supplied the terminal state. Only
the second interpreter run matched all outputs needed for this table.
The signed results, all per-state contrasts and the count-column and
negative-logit changes are in
`$CDP_HOME/comparisons/octave-control-20261220T173854Z-f9e878385b2848b7/`.

| Measure | Division, validated | Division, source | Fitted paths, validated | Fitted paths, source |
|---|---:|---:|---:|---:|
| S1 RD | 0.01155 | 0.02362 | 0.00581 | 0.00606 |
| S1 RR | 0.05186 | 0.09751 | 0.03147 | 0.02802 |
| S1 MAR RD | 0.01308 | 0.03149 | 0.00299 | 0.00453 |
| S1 MAR RR | 0.12428 | 0.13768 | 0.01728 | 0.02304 |
| S3 ATE | 0.00790 | 0.01255 | 0.00572 | 0.00842 |

On these terminal states the denominator change produced a larger
average absolute shift in each group. These are conditional numerical
sensitivities under a common X sample. They say little about the full
posterior effect of changing kernels. The upstream Gibbs sampler,
independence of new X draws and MATLAB runtime behavior remain outside
the scope of this replay. The untouched reference checkout was verified
before and after both runs.
