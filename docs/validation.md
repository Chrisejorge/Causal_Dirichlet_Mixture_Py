# Scientific validation and limits

The sampler passed the prespecified small-problem checks. All three original
workflows ran, and the independent synthetic bias screens passed. **The
84-covariate fits have unresolved mixing problems.** Under the original
allocation method, eight of ten extended Scenario 3 fits had ATE flags.
Across their 40 chains there were only three changes in the total number
of outcome clusters after burn-in. A stable
count can still hide membership changes. The likelihood and sensitivity
analysis also show different fitted states. Do not use a small average bias
as evidence for a precise individual fit.

Start with the [report index and interactive results](#verification-and-report-locations).
For independent estimation checks, use the [four-chain results](#combined-6000-sweep-results).
For sensitivity to the MATLAB choices, see [all supplied sizes](#all-original-sizes-at-the-original-sampling-budget).
These address different questions and use different Monte Carlo budgets.

See the [frozen criteria and designs](validation_protocol.md), [study
identifiers](evidence.yaml), [scientific audit](scientific_audit.md) and
[MATLAB mapping](matlab_mapping.md). CDP_HOME is the external store. The
initial protocol was archived under `references/protocol-v1.md` before the
sampler was implemented. Subsequent protocols identify post hoc work. The
combined protocol matches `references/protocol-tables.md` at SHA-256
2d39e8048e5d72762eda31166ecf4f96252ddc1060feb589bda8eedca193d953.

The primary report and figures are under
`$CDP_HOME/comparisons/validation-20261220T155908Z-3f1e660422854cb2/`.
The [results guide](results.md) shows how to load a fit and inspect
individual chains, imputed values and full snapshots.
Open `report.md` for tables and plots, `fits.csv` for estimates and run IDs,
`groups.json` for full-precision results and `scenario3_chains.csv` for
individual-chain measurements. Read the 64-bit seed columns as strings
when using spreadsheets. All 160 fits in this ledger completed. Summed
fit time was 30,634 s and the maximum worker peak RSS was 362 MiB.
This includes repeated fits and sensitivity studies, counted once per
run ID. The combined table below uses only 105 fits.

## Reading the tables

S1 and S1 MAR use the supplied n=100 files, S3 the n=250 files. Reference
population targets are RD 0.13 and RR 1.5, and ATE 1.503 respectively.
The independent binary, MAR and linear populations have n=300, with RD 0.25,
RR 5/3 and continuous ATE 1.25. Binary ATE equals risk difference.
The scoring files are separate from the observed data and priors.
The source catalog contains 69 valid datasets and one excluded input,
scen3_n1000_run_ID4. It remains byte-identical to the truncated original.

Each estimate is the mean of the **posterior medians** across completed
replicates. Bias is estimate minus target. SD is the sample SD of those
medians. Covered counts the target inside a 95% equal-tailed interval.
Width is the mean interval width. ESS is median bulk ESS, R-hat the maximum
rank split statistic and MCSE the mean standard error of a within-fit
posterior mean. Flags count fits with missing diagnostics, R-hat above
1.01 or bulk ESS below 400 for that effect. The full reports also warn
about tail ESS and nuisance parameters. Thresholds follow the prespecified
screen and [rank-normalized diagnostic methodology](https://arxiv.org/abs/1903.08008).
There are too few replicates to establish coverage calibration.

## Registered evaluation

All 24 fits completed. Four chains per fit, 1,000 sweeps, 300 discarded,
140 effects per chain, five auxiliaries, 512 prior and 256 predictive
draws. The five synthetic bias checks passed. Twenty of 24 ATE series
were flagged, and all 24 fits had at least one warning. Summed run time
was 3,720.0 s, with a largest worker peak of 217.3 MiB.

| Cohort | Effect | Fits | Estimate | Bias | RMSE | SD | Covered | Width | ESS | R-hat | MCSE | Flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | RD | 3/3 | 0.144 | 0.0141 | 0.064 | 0.076 | 3/3 | 0.316 | 38 | 1.0987 | 0.0137 | 3 |
| S1 | RR | 3/3 | 1.567 | 0.0668 | 0.299 | 0.357 | 3/3 | 1.640 | 35 | 1.1033 | 0.0706 | 3 |
| S1 MAR | RD | 3/3 | 0.163 | 0.0332 | 0.040 | 0.028 | 3/3 | 0.330 | 54 | 1.0584 | 0.0117 | 3 |
| S1 MAR | RR | 3/3 | 1.636 | 0.1361 | 0.203 | 0.184 | 3/3 | 1.663 | 56 | 1.0541 | 0.0586 | 3 |
| S3 | ATE | 3/3 | 1.525 | 0.0216 | 1.159 | 1.419 | 2/3 | 2.488 | 135 | 1.2002 | 0.0885 | 3 |
| Synthetic binary | RD | 5/5 | 0.269 | 0.0190 | 0.072 | 0.077 | 5/5 | 0.209 | 190 | 1.0612 | 0.0041 | 5 |
| Synthetic binary | RR | 5/5 | 1.755 | 0.0885 | 0.236 | 0.245 | 5/5 | 0.874 | 185 | 1.0613 | 0.0166 | 5 |
| Synthetic linear | ATE | 5/5 | 1.244 | -0.0063 | 0.075 | 0.083 | 5/5 | 0.468 | 563 | 1.0124 | 0.0052 | 1 |
| Synthetic MAR | RD | 5/5 | 0.276 | 0.0257 | 0.068 | 0.070 | 5/5 | 0.226 | 113 | 1.0505 | 0.0052 | 5 |
| Synthetic MAR | RR | 5/5 | 1.781 | 0.1148 | 0.235 | 0.230 | 5/5 | 0.966 | 121 | 1.0426 | 0.0220 | 5 |

## Exploratory mixing follow-up

The same dataset IDs, masks and random seeds were used. We changed the
budget to four 6,000-sweep chains, 1,500 discarded and 900 effects per chain,
and used four design-preconditioned logistic moves of scale 2.4. Numba
compiled the allocation kernel. The schedule and proposal both changed.
The improvement cannot be attributed to either intervention alone.
All 24 fits completed. Three ATE series were flagged, all in S3. Other
warnings remained in all 24 fits. Summed time 5,571.2 s, peak 346.4 MiB.

| Cohort | Effect | Fits | Estimate | Bias | RMSE | SD | Covered | Width | ESS | R-hat | MCSE | Flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | RD | 3/3 | 0.149 | 0.0186 | 0.072 | 0.085 | 3/3 | 0.333 | 2155 | 1.0031 | 0.0018 | 0 |
| S1 | RR | 3/3 | 1.580 | 0.0797 | 0.332 | 0.395 | 3/3 | 1.683 | 2211 | 1.0026 | 0.0093 | 0 |
| S1 MAR | RD | 3/3 | 0.148 | 0.0175 | 0.040 | 0.044 | 3/3 | 0.334 | 1393 | 1.0082 | 0.0022 | 0 |
| S1 MAR | RR | 3/3 | 1.567 | 0.0666 | 0.226 | 0.265 | 3/3 | 1.739 | 1558 | 1.0069 | 0.0109 | 0 |
| S3 | ATE | 3/3 | 1.593 | 0.0898 | 1.215 | 1.484 | 2/3 | 2.200 | 136 | 1.0479 | 0.0528 | 3 |
| Synthetic binary | RD | 5/5 | 0.271 | 0.0212 | 0.074 | 0.079 | 5/5 | 0.216 | 3115 | 1.0022 | 0.0010 | 0 |
| Synthetic binary | RR | 5/5 | 1.769 | 0.1028 | 0.253 | 0.258 | 5/5 | 0.911 | 3181 | 1.0022 | 0.0043 | 0 |
| Synthetic linear | ATE | 5/5 | 1.249 | -0.0007 | 0.074 | 0.082 | 5/5 | 0.475 | 3549 | 1.0005 | 0.0020 | 0 |
| Synthetic MAR | RD | 5/5 | 0.274 | 0.0236 | 0.071 | 0.075 | 5/5 | 0.221 | 2732 | 1.0015 | 0.0011 | 0 |
| Synthetic MAR | RR | 5/5 | 1.777 | 0.1105 | 0.247 | 0.247 | 5/5 | 0.933 | 2734 | 1.0020 | 0.0046 | 0 |

The single-initial-path check used the three S3 datasets and the same
budget. All three ATE diagnostics cleared the effect screens (max R-hat
1.0010, median ESS 3,514). Their mean estimate was 1.4985, RMSE 1.2068,
coverage 2/3 and width 1.985. All 12 chains had fixed counts at every
depth throughout the retained period. With the usual initial partition,
the corresponding total numbers of count changes were 1, 4 and 5. These
data do not support selecting a start based on ATE diagnostics alone.

As an independent descriptive check, an OLS regression on treatment and all
84 X columns gave coefficients 2.298, 2.398 and −0.193 on the first three
S3 files. Partialling T against the other columns confirmed these coefficients.
The large spread across data replicates is already present without MCMC.
This comparison does not excuse within-dataset chain disagreement.

## Additional replicates

Without retuning, the same extended settings were run on original IDs
4–10 and synthetic IDs 6–25. All 81 fits completed in 39 min 33 s of
elapsed time, 16,143 s summed, with parallel execution. The five
prespecified synthetic bias limits were met. Observed absolute biases were
at most 0.0241 for RD, 0.0638 for RR and 0.0200 for the continuous ATE.
Five of seven additional S3 fits were flagged for ATE.

| Cohort | Effect | Fits | Estimate | Bias | RMSE | SD | Covered | Width | ESS | R-hat | MCSE | Flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | RD | 7/7 | 0.109 | -0.0212 | 0.107 | 0.113 | 6/7 | 0.319 | 2572 | 1.0035 | 0.0016 | 0 |
| S1 | RR | 7/7 | 1.419 | -0.0808 | 0.433 | 0.459 | 6/7 | 1.635 | 2559 | 1.0039 | 0.0083 | 0 |
| S1 MAR | RD | 7/7 | 0.101 | -0.0286 | 0.073 | 0.072 | 7/7 | 0.340 | 1346 | 1.0096 | 0.0022 | 0 |
| S1 MAR | RR | 7/7 | 1.381 | -0.1190 | 0.273 | 0.265 | 7/7 | 1.677 | 1398 | 1.0084 | 0.0110 | 0 |
| S3 | ATE | 7/7 | 1.671 | 0.1684 | 0.340 | 0.319 | 7/7 | 2.138 | 97 | 1.1883 | 0.0685 | 5 |
| Synthetic binary | RD | 20/20 | 0.226 | -0.0240 | 0.052 | 0.047 | 18/20 | 0.212 | 3089 | 1.0038 | 0.0010 | 0 |
| Synthetic binary | RR | 20/20 | 1.603 | -0.0637 | 0.192 | 0.186 | 19/20 | 0.773 | 3128 | 1.0045 | 0.0035 | 0 |
| Synthetic linear | ATE | 20/20 | 1.230 | -0.0199 | 0.132 | 0.134 | 19/20 | 0.472 | 3528 | 1.0018 | 0.0020 | 0 |
| Synthetic MAR | RD | 20/20 | 0.228 | -0.0223 | 0.053 | 0.050 | 19/20 | 0.216 | 2874 | 1.0021 | 0.0010 | 0 |
| Synthetic MAR | RR | 20/20 | 1.609 | -0.0573 | 0.195 | 0.191 | 19/20 | 0.793 | 2883 | 1.0022 | 0.0038 | 0 |

## Combined 6,000-sweep results

Each replicate is counted once per workflow. Complete and masked binary
fits share the same underlying observations. Do not treat them as independent
replicates from one common population. All 105 fits had some diagnostic
warning. In the 75 known-effect synthetic fits the effects had no ESS or
R-hat flag, but the complete-data likelihood had a warning in every fit.
Every original fit had a warning on the count of outcome clusters. The 40
S3 chains changed the counts at the three depths only 3, 12 and 19 times
in total during their retained periods.

| Cohort | Effect | Fits | Estimate | Bias | RMSE | SD | Covered | Width | ESS | R-hat | MCSE | Flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | RD | 10/10 | 0.121 | -0.0093 | 0.098 | 0.102 | 9/10 | 0.323 | 2499 | 1.0035 | 0.0017 | 0 |
| S1 | RR | 10/10 | 1.467 | -0.0326 | 0.405 | 0.426 | 9/10 | 1.650 | 2489 | 1.0039 | 0.0086 | 0 |
| S1 MAR | RD | 10/10 | 0.115 | -0.0148 | 0.065 | 0.066 | 10/10 | 0.338 | 1361 | 1.0096 | 0.0022 | 0 |
| S1 MAR | RR | 10/10 | 1.437 | -0.0633 | 0.260 | 0.265 | 10/10 | 1.695 | 1428 | 1.0084 | 0.0110 | 0 |
| S3 | ATE | 10/10 | 1.648 | 0.1448 | 0.724 | 0.747 | 9/10 | 2.157 | 116 | 1.1883 | 0.0638 | 8 |
| Synthetic binary | RD | 25/25 | 0.235 | -0.0150 | 0.057 | 0.056 | 23/25 | 0.213 | 3115 | 1.0038 | 0.0010 | 0 |
| Synthetic binary | RR | 25/25 | 1.636 | -0.0304 | 0.205 | 0.207 | 24/25 | 0.800 | 3145 | 1.0045 | 0.0037 | 0 |
| Synthetic linear | ATE | 25/25 | 1.234 | -0.0161 | 0.123 | 0.124 | 24/25 | 0.473 | 3531 | 1.0018 | 0.0020 | 0 |
| Synthetic MAR | RD | 25/25 | 0.237 | -0.0131 | 0.057 | 0.057 | 24/25 | 0.217 | 2862 | 1.0021 | 0.0010 | 0 |
| Synthetic MAR | RR | 25/25 | 1.643 | -0.0237 | 0.206 | 0.209 | 24/25 | 0.821 | 2871 | 1.0022 | 0.0039 | 0 |

## Scoring missing values after fitting

`scripts/score_imputations.py` assessed all 4,388 simulated deletions
in the 35 longer masked fits. The masks, hashes and indices matched.
All 140 vectors of per-chain imputation means were reproduced from the final
checkpoint accumulators after restoring input units. Observed-only
continuous centers and scales matched independently. For each deleted
entry we averaged the four chain means. The baseline predicts the mean
of the observed entries in that column within the same dataset.

| Cohort | Column | Deleted | Metric | Bias | CDP loss | Observed mean loss |
|---|---:|---:|---|---:|---:|---:|
| S1 MAR | 0 | 226 | Brier | 0.0153 | 0.1583 | 0.1643 |
| S1 MAR | 1 | 233 | Brier | 0.1345 | 0.1894 | 0.2028 |
| S1 MAR | 2 | 190 | RMSE | 0.0642 | 0.9908 | 1.1605 |
| S1 MAR | 3 | 226 | RMSE | 0.0438 | 1.9581 | 2.1975 |
| Synthetic MAR | 0 | 1,754 | Brier | −0.0047 | 0.2262 | 0.2532 |
| Synthetic MAR | 1 | 1,759 | RMSE | 0.0030 | 0.9827 | 0.9918 |

CDP had lower pooled squared-error loss on all six columns. For the second
binary covariate of S1 MAR it overestimated the masked positive rate by
13.45 percentage points. Lower Brier loss alone does not establish
calibration. The script-generated deletions can depend on other unobserved
covariates. The independent synthetic mask depends only on observed T and Y.
See `comparisons/imputation-20261220T162034Z-e2cfb96488e34df1` for totals.

## Additional synthetic mixture

The four-covariate Sim-7 reconstruction used ten new n=100 replicates with
the extended settings. It tests nonlinear conditional means and unequal
component variances. The target 1.503 agrees with the calculation in the
[audit](scientific_audit.md). The generator is distinct from the 84-X
reference. The fits took 583.5 summed seconds, with peak RSS 355.9 MiB.
Nine fits had a warning on a quantity other than ATE.

| Cohort | Effect | Fits | Estimate | Bias | RMSE | SD | Covered | Width | ESS | R-hat | MCSE | Flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Synthetic Sim-7 | ATE | 10/10 | 1.579 | 0.0756 | 0.632 | 0.662 | 10/10 | 2.224 | 2861 | 1.0037 | 0.0106 | 0 |

## Conditional new-leaf experiment

The [optional transition](mathematics.md) changed only the proposal for new
covariate clusters. The original auxiliary policy remains the default.
The six exploratory fits on S3 replicates 1–3 and the three synthetic ID 1
datasets completed in 730.0 summed seconds with maximum RSS 348.9 MiB.
S3 alone took 479.8 s compared with 3,015.8 s for the earlier extended fits.
There were zero, three and four changes in the total cluster counts after
warmup at the three levels across these 12 chains. Two S3 ATE series were
flagged. Maximum R-hat actually increased to 1.134. The speed benefit does
not establish improved exploration. A single synthetic replicate per task
only tests behavior on that input.

| Cohort | Effect | Fits | Estimate | Bias | RMSE | SD | Covered | Width | ESS | R-hat | MCSE | Flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S3 | ATE | 3/3 | 1.581 | 0.0784 | 1.082 | 1.321 | 2/3 | 2.260 | 119 | 1.1336 | 0.0691 | 2 |
| Synthetic binary | RD | 1/1 | 0.342 | 0.0916 | 0.092 | — | 1/1 | 0.209 | 3268 | 1.0008 | 0.0009 | 0 |
| Synthetic binary | RR | 1/1 | 2.058 | 0.3910 | 0.391 | — | 1/1 | 1.048 | 3261 | 1.0006 | 0.0047 | 0 |
| Synthetic linear | ATE | 1/1 | 1.144 | -0.1062 | 0.106 | — | 1/1 | 0.462 | 3752 | 0.9997 | 0.0019 | 0 |
| Synthetic MAR | RD | 1/1 | 0.352 | 0.1017 | 0.102 | — | 1/1 | 0.207 | 2516 | 1.0002 | 0.0010 | 0 |
| Synthetic MAR | RR | 1/1 | 2.096 | 0.4293 | 0.429 | — | 1/1 | 1.070 | 2782 | 1.0003 | 0.0052 | 0 |

## Gaussian parent move and endpoint verification

Individual subjects can be hard to move when their fitted covariate
density is concentrated in an 84-dimensional cluster. The optional
Gaussian parent move reassigns an entire treatment group, preserving all
its covariate clusters. It is an extra update under the same joint prior.
Both comparison arms use conditional leaves. The additional arm includes
one parent move every tenth sweep. The original allocation remains the
default. These follow-ups were triggered by the n=250 results and do not
enter the primary report. The [worked comparison for replicate 1](results.md#when-two-estimates-agree-but-the-chains-disagree)
shows how to load the matched fits and inspect chain medians and counts.

The initial three comparisons met the prospective criterion for running
IDs 4–10. In those seven further pairs, ATE flags went from five to zero,
median bulk ESS from 78 to 3,539 and maximum R-hat from 1.165 to 1.008.
The corresponding mean estimates were 1.6819 and 1.6814. All ten fits
of each kind completed. The combined ten-replicate results are below.

| Allocation method | Estimate | Bias | RMSE | SD | Covered | Width | Median ESS | Min ESS | Max R-hat | MCSE | Flags | Summed seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior leaf proposals | 1.648 | 0.145 | 0.724 | 0.747 | 9/10 | 2.157 | 116 | 15 | 1.1883 | 0.0638 | 8 | 10,295 |
| Conditional leaves | 1.652 | 0.149 | 0.661 | 0.679 | 9/10 | 2.144 | 83 | 16 | 1.1647 | 0.0683 | 7 | 1,597 |
| Conditional leaves with parent move | 1.629 | 0.126 | 0.707 | 0.734 | 9/10 | 1.842 | 3,525 | 1,594 | 1.0080 | 0.0084 | 0 | 1,525 |

**Interpretation.** The move improved ATE chain agreement here. It did
not consistently reduce RMSE. With the move enabled, the 40 chains
changed outcome counts 35 times during the retained periods, treatment
counts 9 times and covariate counts 17 times. Every fit had warnings.
Under one initial path the three initial cases gave mean ATE 1.4943
and worst R-hat 1.0009, yet the counts never changed after warmup.
Sparse changes can reflect either concentrated support or slow mixing.

To check the outcome counts independently, condition on the terminal
treatment partition in each chain. With K outcome clusters of sizes
$n_j$ and L treatment clusters, integrating the two Exp(1) concentrations
gives a grouping mass proportional to

$$\left[\int_0^\infty e^{-a}a^K B(a,n)\,da\right]
  \left[\int_0^\infty e^{-b}b^L\prod_j B(b,n_j)\,db\right]
  \prod_j p(y_j\mid A_j).$$

Here B is the beta function. This follows by cancellation of the gamma
factors in [the block move derivation](mathematics.md). For each root,
integrate $N(A_j\beta_0,sI+4A_jA_j^T)$ over the unit exponential law for
$1/s$. The diagnostic uses the singular values of the observation design
and holds the pooled regression center fixed. It enumerates every grouping
of the intact treatment clusters. Across 144 terminal states, none had
more than eight groups. The maximum change in any log integral between
the two quadrature resolutions was $1.14\times10^{-13}$. This is a
numerical consistency check, with additional small-case analytic tests.

Using the prespecified strong disagreement criterion, 32/40 prior-leaf
and 34/40 conditional-leaf endpoints had multiple roots despite a
conditional probability above 0.99 of just one. With a parent move the
count was 0/40. In replicate 10, chain 3, this move retained two roots
at the endpoint. The conditional probability of one was only 0.121.
On replicate 5, chain 1 of the prior-leaf method, the probability of
one was 0.0048. Both examples demonstrate that a fixed single-cluster
answer would discard supported splits. The terminal treatment partitions
can differ across chains and methods. The calculation does not establish
the unconditional number of roots or convergence of lower levels.

The detailed report is in
`$CDP_HOME/comparisons/outcome-partitions-20261220T161750Z-b54a97e32ce44c18/report.md`.
It includes the per-chain table, the diagnostic plot and the run IDs.
Run `python scripts/scenario3_diagnostic.py` to recompute the checks from
saved fits. The model configuration `configs/experiments/scenario3_parent.yaml`
matches all ten block fits and requires the fast extra.

## Independent numerical checks

The sampler uses shared analytic functions. The tests also compare to
separate scalar calculations, SciPy densities, numerical quadrature and exact
finite partition enumeration. The two joint-law checks fix the coefficient
prior centers rather than estimating them from the same tiny dataset. For
the fifth observation test the two logistic expectations under the centered
normal priors equal 1/2 by symmetry. This removes finite base-integration
noise from that check. The ordinary MC implementation is also tested
against row-by-row prior predictions and path frequencies.

| Check | Independent result | Observed | Absolute tolerance |
|---|---:|---:|---:|
| Root concentration mean | 1.34944 | 1.34109 | 0.05 |
| Shared treatment concentration | 1.20148 | 1.20394 | 0.05 |
| Shared covariate concentration | 1.19674 | 1.19804 | 0.05 |
| Gaussian intercept mean, independent prior | 1.56539 | 1.57663 | 0.05 |
| Gaussian precision mean, independent prior | 0.76779 | 0.76712 | 0.05 |
| Integrated precision, scaled prior | 0.81818 | 0.81170 | 0.05 |
| Standardized variance, scaled prior | 1 | 1.00156 | 0.05 |
| Continuous imputation mean | 0.64126 | 0.65356 | 0.05 |
| Logistic intercept, isotropic | 0.97347 | 0.97029 | 0.07 |
| Logistic intercept, preconditioned | 0.97347 | 1.00020 | 0.07 |

The 154 unlabelled partitions of four subjects yielded the following
posterior expectations for a fixed set of concentrations. Sharing probabilities
refer to subjects 0 and 1. Count tolerances were 0.10 and probability
tolerances were 0.06.

| Level | Count exact | Prior proposals | Conditional leaves | Share exact | Prior proposals | Conditional leaves |
|---|---:|---:|---:|---:|---:|---:|
| Outcome | 2.25399 | 2.25813 | 2.24493 | 0.41371 | 0.40953 | 0.41647 |
| Treatment | 2.86429 | 2.86227 | 2.86293 | 0.25621 | 0.25680 | 0.25573 |
| Covariate | 3.33012 | 3.33080 | 3.32173 | 0.13924 | 0.13860 | 0.14113 |

With random concentrations and one missing binary X, integrate both
completions and all partitions of four and five subjects. The exact
probability of X4=1 was 0.474830. The default and conditional kernels gave
0.469600 and 0.473150. The maximum errors across the eight predictive
probabilities for a fifth subject were 0.001267 and 0.000680 respectively
against a limit of 0.02. See `tests/statistical/test_partition_oracle.py`.
The 84-dimensional tail test makes every direct X density product underflow
and checks the normalized conditional predictions to 1e-11 absolute.

Using known propensities on 100,000 independent samples per generator gave
binary potential means 0.37466 and 0.62490 (expected 0.375, 0.625), continuous
means 1.48996 and 2.75461 (expected 1.5, 2.75), and Sim-7 ATE 1.50454
(expected 1.50319). Each was within five standard errors. These checks
validate the generators and scoring targets independently of CDP.

### Multivariate Gaussian posterior

The independent check integrates in observation space, with response
covariance $sI+vAA^T$ and adaptive quadrature over the inverse variance.
The treatment model uses 32-node Gauss–Hermite quadrature in each of three
dimensions. The leaf contribution uses a beta integral and a joint Student
t density. The sampler works in coefficient space. With four mixed-X
observations, each row below describes the posterior across all 154
nested partitions. The slope and noise precision refer to the outcome
cluster of the first subject. The additional move is described in
[mathematics](mathematics.md). Both priors met all six prespecified limits
with the move disabled and with one move every third sweep.

| Prior | Method | Theta | Psi | Omega | E[slope] | E[slope²] | E[precision] |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent | Quadrature | 1.96148 | 2.75845 | 3.21226 | 0.42013 | 1.38459 | 2.35294 |
| Independent | Prior proposals | 1.96353 | 2.76340 | 3.20107 | 0.41077 | 1.38424 | 2.33298 |
| Independent | Plus parent move | 1.96027 | 2.75113 | 3.21307 | 0.42090 | 1.37314 | 2.37082 |
| Scaled | Quadrature | 1.98867 | 2.77961 | 3.22638 | 0.43118 | 0.85416 | 2.77993 |
| Scaled | Conditional leaves | 1.99607 | 2.78453 | 3.22407 | 0.42274 | 0.85505 | 2.80002 |
| Scaled | Plus parent move | 2.00873 | 2.79727 | 3.23333 | 0.43946 | 0.85705 | 2.76930 |

## Profiling

Initial cProfile data on 30 sweeps attributed 0.708 of 0.816 s in S1 and
2.780 of 2.855 s in S3 to allocations. S3 spent 1.189 s just drawing leaf
auxiliaries. The compiled option uses the same state, likelihood, allocation,
proposal and insertion functions as NumPy. Stable slots maintain counts
incrementally. Prior integration uses memory-bounded blocks and separate
RNG streams. Linear regression samples use Cholesky solves.

Warm wall-clock medians in seconds over three repeats of 30 sweeps, including
five effect evaluations each, from `$CDP_SCRATCH/profiles/*-v3` are below.
Both options used the same settings and seeds within each proposal. The
conditional proposal consumes different random draws. These are small
benchmarks on a shared CPU system.

| Data | NumPy prior | Numba prior | NumPy conditional | Numba conditional |
|---|---:|---:|---:|---:|
| S1 | 0.4553 | 0.1679 | 0.3164 | 0.0929 |
| S1 MAR | 0.4369 | 0.1578 | 0.3251 | 0.0961 |
| S3 | 2.0595 | 1.3713 | 0.8577 | 0.2070 |

Both backends gave exactly equal values in all 17 compared arrays for each
proposal and dataset. The prior path also matched the arrays saved before
optimization. Warm process peaks reached 156 MiB with NumPy and 270 MiB
with cached Numba. A separate cold compile run peaked near 475 MiB.
The table excludes compilation and initialization. Worker processes may
reuse memory, so RSS is a per-process high-water mark. Aggregate times
sum individual elapsed durations, which overlap when running in parallel.

A final five-repeat recheck on the installed package at
`$CDP_SCRATCH/profiles/*-verified` compared each NumPy run with its v3
reference, then compared Numba with the final NumPy run. All twelve
comparisons were bit-identical on each of the 17 recorded arrays.
These warm medians were measured during the larger experiment. Times
are for 30 sweeps. The ratio in each column compares the same proposal.

| Data | NumPy prior, s | Numba prior, s | Speedup | NumPy conditional, s | Numba conditional, s | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 0.4541 | 0.1687 | 2.69× | 0.3194 | 0.0884 | 3.61× |
| S1 MAR | 0.4428 | 0.1588 | 2.79× | 0.3289 | 0.0964 | 3.41× |
| S3 | 2.0560 | 1.3780 | 1.49× | 0.8751 | 0.2095 | 4.18× |

Peak worker RSS in this final check reached 158.3 MiB for NumPy
and 272.1 MiB for Numba. The compiled backend is optional. It increases
per-worker memory use even after compilation.

## Complete input grid and storage planning

The short `sizes` study ran both 120-sweep chains on every eligible original
dataset. That is 40 Scenario 1 fits, 40 with simulated missingness and
29 Scenario 3 fits, with no failures and one invalid input excluded.
The n=1000 rejected file remained byte-identical to the original.
Batch wall times were 46.3, 47.1 and 511.2 seconds. Largest worker peak
RSS was 366.1 MiB. The ten n=3000 fits alone used 1,288 summed seconds.
Twenty retained effects per chain make this an operational check only.

`cdp run --config configs/experiments/paper_scenario3.yaml --dry-run`
reported 838.70 MiB for the 30 planned entries before exclusions. The two
full binary grids each estimated 263.53 MiB. Estimates include space for
rotating generations, posterior arrays and figures. Dataset copies and
shared environment files are accounted for separately. The full grid and
the original launcher-size comparison have different denominators.

## Diagnostic calibration

Four stationary Gaussian chains of 12,000 draws each yielded the following
comparison with known large-sample autocorrelation sums. The full inputs
and tolerances were frozen in `references/protocol-diagnostics.md`, SHA-256
5efa5909427d8f8d22fb5b1d13c87fef1a91a8fecc52e228b9c0ee51e074ce65.

| Correlation | Analytical ESS | Bulk ESS | Analytical MCSE | Mean MCSE | R-hat |
|---:|---:|---:|---:|---:|---:|
| 0 | 48,000 | 48,233 | 0.004564 | 0.004563 | 0.99996 |
| 0.8 | 5,333 | 5,137 | 0.013693 | 0.013946 | 1.00028 |

Both satisfied the 20% ESS, 15% MCSE and 1.01 R-hat limits.
After shifting the last independent chain by 2 SD, R-hat rose to
1.31894 and triggered the warning. Constant traces and three-draw
traces correctly lacked diagnostics. These tests do not assess convergence
of any particular fitted CDP chain.

## Treatment parent update checks

The optional [treatment move](mathematics.md) was tested against the
same integrated posteriors as the other kernels. The means of 100,000
Pólya–Gamma draws at logits 0, −2, 8 and 40 were 0.250331, 0.190688,
0.062434 and 0.012496. Each agreed with its known mean to within
0.16% relative error. Augmented partition weights agreed with independent
observation-space densities for two and ten coefficient columns.
The joint binary missing-X test gave posterior probability 0.479000
against 0.474830. The largest absolute error in any fifth-observation
probability was 0.000970. The Gaussian reference rows above apply here
also. With the additional move every second sweep and an outcome move
every third sweep, all registered limits held.

| Prior | Theta | Psi | Omega | E[slope] | E[slope²] | E[precision] |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 1.96913 | 2.76113 | 3.21267 | 0.42524 | 1.42223 | 2.36279 |
| Scaled | 1.98747 | 2.78193 | 3.22367 | 0.42324 | 0.83877 | 2.80258 |

The treatment protocol was frozen as `references/protocol-treatment.md`,
SHA-256 314277781eadfa10be6264aa69ad31a8eb9b5a3ce161097f01ba4709759f24dc.
See `$CDP_SCRATCH/logs/oracle-treatment.log`. Restoring both kinds
of moves on a dataset with missing X recovered the full state, posterior,
imputations and generator states exactly.

### Measured treatment and covariate grouping

The study used the Gaussian parent move every tenth iteration in both arms,
then added a treatment assignment of one covariate group at the same interval.
All 10 additional fits completed with no failures. Each had at least one
warning. These are **sensitivity** results on revisited datasets, with the
same four-chain budgets, observations and random seeds. They are separate
from the 160-fit report.

| Method and IDs | Estimate | Bias | RMSE | SD | Covered | Width | Median ESS | Max R-hat | MCSE | ATE flags | Changes in θ / ψ / ω counts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Outcome move 1–3 | 1.508 | 0.005 | 1.197 | 1.466 | 2/3 | 1.925 | 3,510 | 1.0025 | 0.0085 | 0 | 0 / 2 / 2 |
| Both moves 1–3 | 1.498 | −0.005 | 1.190 | 1.458 | 2/3 | 1.971 | 3,627 | 1.0000 | 0.0084 | 0 | 0 / 137 / 0 |
| Outcome move 4–10 | 1.681 | 0.178 | 0.318 | 0.285 | 7/7 | 1.807 | 3,539 | 1.0080 | 0.0084 | 0 | 35 / 7 / 15 |
| Both moves 4–10 | 1.670 | 0.167 | 0.301 | 0.271 | 7/7 | 1.821 | 3,424 | 1.0112 | 0.0084 | 1 | 54 / 337 / 6 |
| Both moves 1–10 | 1.618 | 0.115 | 0.699 | 0.727 | 9/10 | 1.866 | 3,457 | 1.0112 | 0.0084 | 1 | 54 / 474 / 6 |

The additional update increased the number of changes in treatment group
counts in both cohorts. Among the first 137 changes, 122 were on ID 2 alone.
Over all ten datasets, changes in leaf counts decreased from 17 to 6.
Replicate 10 exceeded the R-hat threshold for ATE. Mean complete-data
log likelihood over chains was −18,910.4 with both moves, compared with
−18,879.9 with the outcome move alone. These condition on different
allocations. They are not suitable for selecting a preferred sampler.
Summed times were 1,523.8 and 1,524.7 s respectively. The peak worker
RSS with both moves was 350.4 MiB.

### Conditional split and merge diagnostics

The prospective local test in `references/protocol-leaves.md` uses the
drawn covariate concentration c and the terminal partitions of the
upper two levels. Write $m(S)$ for the integrated leaf likelihood over
a set of subjects S. For $S=A\cup B$ with disjoint nonempty A and B,
the exact posterior odds of splitting this leaf versus keeping it intact
while holding the remaining partition fixed are

$$c\frac{\Gamma(|A|)\Gamma(|B|)}{\Gamma(|S|)}
\frac{m(A)m(B)}{m(S)}.$$

For a merger of siblings take the reciprocal. The treatment and outcome
factors cancel. Binary columns use beta integrals. Continuous columns
use a multivariate Student t density with two degrees of freedom, zero
center and scale matrix $I+2\mathbf{1}\mathbf{1}^T$. Independent density
calculations and a tiny enumerated example verify this computation. For
each terminal leaf test every cut in the ranking by the first principal
component of the 44 standardized continuous covariates. Strong means at
least one alternative has odds above 100 to 1 against the current state.
Compare co-membership without using cluster IDs. Pair disagreement is the
fraction of subject pairs assigned together in one chain and apart in
another, averaged over all six pairs of chains and all fits.

| Allocation method | Terminal states | Cuts | Mergers | Strong alternatives | Pair disagreement |
|---|---:|---:|---:|---:|---:|
| Prior proposals | 40 | 9,839 | 26 | 4 | 17.70% |
| Conditional leaves | 40 | 9,840 | 26 | 5 | 15.08% |
| Conditional and outcome move | 40 | 9,833 | 24 | 8 | 15.74% |
| Conditional and both moves | 40 | 9,839 | 12 | 4 | 12.65% |
| Prior proposals, one initial path on IDs 1–3 | 12 | 2,984 | 0 | 12 | 27.98% |
| Conditional and outcome move, one initial path on IDs 1–3 | 12 | 2,964 | 3 | 4 | 20.54% |

With both moves all four strong alternatives were mergers. This falls
below the prespecified majority criterion for another split or merge
experiment. Under prior proposals with one initial path, every endpoint
had a much better supported split even though ATE diagnostics were good.
The restricted set of cuts cannot establish mixing or rule out other
plausible partitions. Keep these warnings in any scientific interpretation.

See `$CDP_HOME/comparisons/treatment-partitions-20261220T164607Z-afb8ef921d454fd6/report.md`
for the diagnostic figure and unrounded tables. Use
`python scripts/scenario3_diagnostic.py --treatment` to recalculate.

## Executable reference comparisons

GNU Octave 8.4.0 ran 14 selected functions from the pinned reference
over two sets of fixtures. In the first set, the two effect routines
could not resize a zero-column matrix. Two unmodified attempts passed
20/23 checks. Temporary copies with one count column preallocated passed
23/23 with no other numerical output changes. The separate unmodified
membership and logistic comparisons passed 26/26. The checks include
independent calculations and Python results. See [the scientific
audit](scientific_audit.md#executable-reference-checks-under-gnu-octave)
for all measured discrepancies, substitutions, seeds and evidence.
Neither a MATLAB run nor full end-to-end interpreter parity was obtained.

## Matched comparison at original launcher sizes

These 58 additional fits constitute 29 data and mask pairs under two
Python implementations of the scientific choices in the [audit](scientific_audit.md).
They used the compiled assignment loop, a single 10,000-sweep chain per
fit and the inclusive MATLAB schedule. The default optional group moves
were off. All 58 completed and all had diagnostic warnings. The one
incomplete input was excluded once per policy. Elapsed time was about
68 minutes in parallel, 33,302 summed seconds, with peak worker RSS
366.0 MiB. The sample size in the third row group is 1,000, unlike
the multichain study at n=250.

| Workflow | Quantity | Policy | Estimate | Bias | RMSE | SD | Covered | Width | Median ESS | Mean MCSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1, n=100 | RD | Validated | 0.1229 | −0.0071 | 0.1027 | 0.1080 | 9/10 | 0.3048 | 46.4 | 0.0126 |
| S1, n=100 | RD | Source | 0.1185 | −0.0115 | 0.0974 | 0.1019 | 9/10 | 0.3591 | 33.8 | 0.0200 |
| S1, n=100 | RR | Validated | 1.4756 | −0.0244 | 0.4377 | 0.4606 | 9/10 | 1.5097 | 45.3 | 0.0632 |
| S1, n=100 | RR | Source | 1.4887 | −0.0113 | 0.4254 | 0.4482 | 10/10 | 2.0248 | 31.9 | 0.1101 |
| S1 MAR, n=100 | RD | Validated | 0.1360 | +0.0060 | 0.1212 | 0.1276 | 9/10 | 0.3378 | 30.4 | 0.0213 |
| S1 MAR, n=100 | RD | Source | 0.1440 | +0.0140 | 0.1110 | 0.1160 | 9/10 | 0.3736 | 18.5 | 0.0240 |
| S1 MAR, n=100 | RR | Validated | 1.6135 | +0.1135 | 0.6417 | 0.6658 | 9/10 | 2.0221 | 23.4 | 0.1317 |
| S1 MAR, n=100 | RR | Source | 1.6429 | +0.1429 | 0.6099 | 0.6250 | 9/10 | 2.3300 | 23.7 | 0.1618 |
| S3, n=1000 | ATE | Validated | 1.7010 | +0.1980 | 0.2971 | 0.2349 | 7/9 | 0.8876 | 67.4 | 0.0431 |
| S3, n=1000 | ATE | Source | 1.7175 | +0.2145 | 0.3221 | 0.2549 | 5/9 | 0.5208 | 40.7 | 0.0296 |

Average absolute changes in posterior medians between policies were
0.0211 RD and 0.0955 RR on S1, 0.0385 RD and 0.1226 RR on S1 MAR and
0.0514 ATE on S3. These changes include Monte Carlo variation and multiple
changes to the algorithm. The comparison cannot identify a cause for the
change in any one interval. Coverage estimates from nine or ten replicates
are imprecise. R-hat is unavailable for these single-chain fits and 81
retained effects give limited tail resolution. The source-policy MAR cases
also have access to pre-deletion values during initialization.

The [comparison script](../scripts/compare_policies.py) verified each
matched input hash, model settings, seed and mask. The four binary ID 1
repeats reproduced all six saved arrays of the corrected matched pilot.
See `$CDP_HOME/comparisons/policy-comparison-20261220T170841Z-94bb4774de2844cc/`
for `report.md`, `pairs.csv`, `groups.json`, `evidence.json` and
`estimates.png`. Keep both the original exclusions and pilot evidence.

## Comparison with the thesis tables

[Chapter 4, pp. 77–81](https://opus.lib.uts.edu.au/bitstream/10453/147357/2/02whole.pdf#page=95)
describes ten datasets per simulation, each with 100 subjects. The
continuous Sim-7 comparison therefore uses four generated covariates.
The supplied 84-covariate Scenario 3 files have different dimensions
and no n=100 group. The comparison below uses the ten earlier
Sim-7 datasets, with verified matching model seeds and input checksums.
The two single-chain policies use the computational budget above.
All **20 additional Sim-7 fits** completed. Every fit had warnings and
R-hat was unavailable. The 40 binary fits are those already counted
in the preceding table.

| Sim-7 policy | ATE | Bias | RMSE | SD | Covered | Width | Median ESS | Mean MCSE | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validated | 1.5790 | +0.0760 | 0.5838 | 0.6101 | 9/10 | 2.0420 | 72.2 | 0.0638 | 284.3 | 358.2 |
| Source | 1.5526 | +0.0496 | 0.6962 | 0.7320 | 8/10 | 2.2328 | 40.9 | 0.1422 | 348.9 | 360.1 |

For replicate errors e, the mean absolute error (MAE) averages |e|.
Absolute bias takes the absolute value of the mean of e. With sample
standard deviation s across R estimates, RMSE² = bias² + (R−1)s²/R.
This identity and |bias| ≤ MAE ≤ RMSE held to 1e−12 in every group.
All three quantities can be useful. For Sim-7 the source policy had
lower absolute bias but higher MAE and RMSE across these ten replicates.

| Workflow | Effect | Validated MAE | Source MAE | Printed Abias | Validated SD | Source SD | Printed ESD |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | RD | 0.0844 | 0.0747 | 0.0743 | 0.1080 | 0.1019 | 0.0957 |
| S1 | RR | 0.3562 | 0.3148 | 0.2966 | 0.4606 | 0.4482 | 0.3879 |
| S1 MAR | RD | 0.0899 | 0.0666 | 0.0727 | 0.1276 | 0.1160 | 0.1000 |
| S1 MAR | RR | 0.4600 | 0.3826 | 0.3233 | 0.6658 | 0.6250 | 0.4700 |
| Synthetic Sim-7 | ATE | 0.5216 | 0.6042 | 0.4477 | 0.6101 | 0.7320 | 0.6097 |

The two printed columns come from the CDP entries of
[Tables 4.4–4.5](https://opus.lib.uts.edu.au/bitstream/10453/147357/2/02whole.pdf#page=98).
The text describes absolute differences but omits the full aggregation
code. We do not know whether the printed Abias was calculated exactly
as MAE here. Neither original sample identities, simulated masks nor
RNG streams have been matched to the printed results. The comparison
is descriptive, without an agreement threshold. See the
[analysis script](../scripts/thesis_tables.py) and
`$CDP_HOME/comparisons/thesis-tables-20261220T172214Z-3c6815aab0c748a5/report.md` for
the alternative measures and all run IDs.

## Reference checks on complete fitted states

The additional archived plans in `$CDP_HOME/references` are independent
of the earlier experiment registrations. The SHA-256 values are
`8a797d1c87541740d79978950a146939ff513a44a2aece7f42ddccac25dd962d`
for [the fixed-state replay](reference_replay_protocol.md) and
`828accdb2c75c16b5de5415ed66592f0cc00600d7f793f57e6ca1edd12958a32`
for [the follow-up calculation](control_probability_protocol.md).
Each script verified the archived plan before invoking Octave.
The [scientific audit](scientific_audit.md#fixed-state-replay-on-the-original-datasets)
gives the source locations, numerical example, unchanged thresholds
and measured changes under each formula.

In two runs of about 101 and 107 summed seconds, all 58 final states
matched the source counts and log likelihoods. The first replay failed
on 29 of 116,000 predictions and 2 of 98 effects. All failures occurred
in high-dimensional control predictions or the resulting ATE. The
second replay changed how Octave computes the control probability
for occupied treatment groups. All predictions and effects passed.
The raw cases and failed tests remain accessible from
`$CDP_HOME/comparisons/control-precision-20261220T174109Z-7585e26345b24761/report.md`.
This replay reuses the launcher fits and has no additional data replicates.

## Recovery and data integrity

Two final process tests stopped Scenario 1 MAR at n=50, ID 2, after
65 sweeps on chain 1 and 10 on chain 2. The first sent SIGTERM to
a NumPy sampler with prior proposals. The second sent SIGKILL to a
Numba sampler with conditional leaves. Each resumed to 65 sweeps per
chain and matched its independently repeated uninterrupted run
**exactly** on the effects, traces, MH counts, missing indices,
last imputations and posterior imputation means. See the two
`verification.json` files in the `release_term` and `release_kill`
entries of [the ledger](evidence.yaml).

The tests interrupt parallel batch execution and verify the resulting
queued and interrupted work, preservation of completed jobs and
resumption. They exercise a truncated newest generation, two unusable
generations, changed inputs and settings, and atomic write failure.
Eight more cases with recomputed matching file hashes test malformed
stored positions, trace data, MH counts, binary imputations, shapes,
unexpected fields, generator identity and memberships. Each failed
before altering a fresh chain. Separate tests resolve compact labels
in full snapshots back to the live subject-level parameters. Report
refresh preserves both the posterior and checkpoint generations.
The store checker also detects changed coverage and duplicate run IDs.

## Installation and test evidence

The editable checkout under Python 3.12.16 passed **205 tests in
289.39 s**, with both optional extensions. Statement coverage of
`src/cdp` was 2,345/2,450 (95.71%). Ruff lint and format checks
passed on 87 Python files. All 39 installed distributions passed the
uv dependency check. See `$CDP_SCRATCH/logs/pytest-recovery.log` and
`$CDP_SCRATCH/coverage-recovery.json`.

With the final external cache paths the complete suite passed again,
**205 tests in 264.14 s** with the same coverage. See
`$CDP_SCRATCH/logs/pytest-archive.log` and
`$CDP_SCRATCH/coverage-archive.json`. No bytecode, tool cache,
posterior or run files remained in the source checkout.

A fresh offline build made a wheel from the source archive. In a new
environment with only core requirements, the wheel ran all three
examples. After adding pytest, the extracted archive's tests passed
**192 cases in 150.74 s**. Eight Numba and five Pólya–Gamma cases
were skipped as expected. Isolated Python import verified that the
installed package came from the clean environment's site-packages.
All 41 Python modules matched the checkout byte for byte. The log is
`$CDP_SCRATCH/wheel-recovery-ksviJjqw/install.log`.
The wheel matched the earlier build with SHA-256
`8859df31412a3bb61c88bf2bd8e48b141c50039e7b34cba3abd4d484fe5510b7`.
The final wheel, source archive and SHA256SUMS are in
`$CDP_HOME/references/distributions/cdp-0.1.0-8859df31412a`. The
source archive includes the documentation and external cache settings.
See the [handoff](next_session.md#environment) for verification commands.
The earlier wheel verification also exercised the README commands,
posterior round trip and figure generation in
`$CDP_SCRATCH/readme-check-HhDOXXuo`. All 18 YAML experiments
parsed. Short examples and installation checks are separate from
the scientific studies.

### Public API at 10,000 sweeps

The [public API example](../README.md#python-api) was also exercised
with the requested 10,000 iterations, 2,000 burn-in, four chains,
random state 42 and other default settings. The input was Scenario 1
n=100, ID 1. The portable wheel received NumPy arrays. The compiled
editable package received the same observations in a pandas DataFrame
and Series. Neither fit wrote files to its working directory or
experiment store before the explicit save. Both reloaded successfully.

| Implementation | Sampling seconds | Peak RSS, MiB | Bulk ATE ESS | ATE R-hat |
|---|---:|---:|---:|---:|
| NumPy, installed wheel | 683.27 | 137.91 | 140.1 | 1.03856 |
| Numba, editable | 307.45 | 263.26 | 140.1 | 1.03856 |

For each of the four effect quantities all 32,000 retained draws
agreed bit for bit. All 40,000 sweep records, MH counts, estimates,
warnings and the two saved diagnostic figures also matched. This
single timing pair is descriptive. The effect still had an elevated
R-hat and low bulk ESS. This engineering check is separate from the
study cohorts. See
`$CDP_HOME/comparisons/api-check-20261220T175803Z-2e96b50ad1314a15/report.md` for both
model IDs, saved results, script, input hash, diagnostics and runtimes.

## Recovery of the largest experiments

The supplementary launcher exited with code 143 on 20 December 2026
at 17:58 UTC. It left 20 n=3000 fits between 8,000 and 8,800 sweeps.
The first attempts and both checkpoints per fit are in
`$CDP_HOME/comparisons/sample_sizes-20261220T164658Z-b3cffad3457f4aef/interruption/`.
The CLI detected that the writers had exited. Both batches resumed
with the same run IDs, code fingerprints, inputs, settings and
dependencies. The other 20 assigned fits at n=250 were queued at the
time of the interruption. They each started once. No fits were dropped.

We compared all pre-interruption effects, traces and MH counts with the
final saved arrays. All 40 generations matched, representing 167,700
pre-interruption sweeps and 1,297 effect draws across the latest states.
An [independent replay](../scripts/verify_grid_recovery.py) started
each chain at the **older** generation, ran without restarting across
the recovery boundary and continued to sweep 10,000. It verified the
full state at the saved boundary and at the end. For **20 of 20**
chains, all arrays matched by SHA-256, shape and dtype, and both
generator states, iterations and posterior positions matched exactly.

The replay took 17,833.19 summed seconds for 34,300 sweeps on ten
workers. It contributed no new posterior samples to the comparisons.
See `$CDP_HOME/comparisons/grid-recovery-20261220T180225Z-be62087161f04106/report.md` for the
per-fit positions, replay durations and verification records. The
reported experiment times include the recorded time of both attempts.
Elapsed work after the last checkpoint and before the lost process
exited is unmeasured. Time awaiting recovery is excluded.

## All original sizes at the original sampling budget

The [matched comparison](../scripts/compare_policies.py) combines the
58 launcher fits above with 160 additional fits. All 218 eligible
fits completed. The 12 batches covered 40 binary, 40 MAR and 29
continuous inputs **per policy**. There are 69 distinct complete
source files. The MAR study masked the same 40 files used in the
binary study. Scenario 3 at n=1,000 omits ID 4 in both policies.
The six fits with the same settings as the corrected pilot matched
its six saved arrays exactly. They appear only once in this table.

Read `$CDP_HOME/comparisons/full-grid-20261220T183728Z-70c22b3d812a47d5/report.md`
for diagnostics, costs, bias, empirical SD and widths. In the same
directory, `pairs.csv` has 189 paired contrasts and `estimates.png`
shows the individual medians and paired differences. An independent
calculation from the exported medians and interval endpoints agreed
with the reported means, bias, RMSE, empirical SD, coverage and widths
at relative and absolute tolerance 1e-13.

Validated (V) and source (S) are both Python implementations. The
point estimates average replicate posterior medians. Covered counts
the intervals including the target under each policy's coverage rule.
The final column averages the **absolute within-replicate difference**
of the medians. It can be substantial even when the two means agree.

| Workflow | n | Effect | Validated | Source | RMSE V | RMSE S | Covered V | Covered S | Mean absolute shift |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | 50 | RD | 0.1326 | 0.1359 | 0.1025 | 0.1047 | 10/10 | 10/10 | 0.0158 |
| S1 | 50 | RR | 1.4615 | 1.5086 | 0.3824 | 0.4149 | 10/10 | 10/10 | 0.0829 |
| S1 | 100 | RD | 0.1229 | 0.1185 | 0.1027 | 0.0974 | 9/10 | 9/10 | 0.0211 |
| S1 | 100 | RR | 1.4756 | 1.4887 | 0.4377 | 0.4254 | 9/10 | 10/10 | 0.0955 |
| S1 | 250 | RD | 0.0969 | 0.0949 | 0.0497 | 0.0510 | 9/10 | 9/10 | 0.0068 |
| S1 | 250 | RR | 1.3851 | 1.3907 | 0.2030 | 0.2080 | 9/10 | 9/10 | 0.0404 |
| S1 | 1,000 | RD | 0.1389 | 0.1383 | 0.0332 | 0.0365 | 9/10 | 8/10 | 0.0053 |
| S1 | 1,000 | RR | 1.5639 | 1.5781 | 0.1847 | 0.2126 | 8/10 | 8/10 | 0.0224 |
| S1 MAR | 50 | RD | 0.1152 | 0.1343 | 0.0792 | 0.1125 | 10/10 | 10/10 | 0.0423 |
| S1 MAR | 50 | RR | 1.3875 | 1.4781 | 0.3103 | 0.4490 | 10/10 | 10/10 | 0.1943 |
| S1 MAR | 100 | RD | 0.1360 | 0.1440 | 0.1212 | 0.1110 | 9/10 | 9/10 | 0.0385 |
| S1 MAR | 100 | RR | 1.6135 | 1.6429 | 0.6417 | 0.6099 | 9/10 | 9/10 | 0.1226 |
| S1 MAR | 250 | RD | 0.0989 | 0.1178 | 0.0511 | 0.0378 | 9/10 | 10/10 | 0.0222 |
| S1 MAR | 250 | RR | 1.3999 | 1.5246 | 0.2085 | 0.2183 | 9/10 | 10/10 | 0.1351 |
| S1 MAR | 1,000 | RD | 0.1377 | 0.1617 | 0.0347 | 0.0413 | 9/10 | 9/10 | 0.0275 |
| S1 MAR | 1,000 | RR | 1.5651 | 1.6946 | 0.1964 | 0.2681 | 8/10 | 9/10 | 0.1508 |
| S3 | 250 | ATE | 1.6552 | 1.5745 | 0.6998 | 0.5913 | 9/10 | 6/10 | 0.1889 |
| S3 | 1,000 | ATE | 1.7010 | 1.7175 | 0.2971 | 0.3221 | 7/9 | 5/9 | 0.0514 |
| S3 | 3,000 | ATE | 1.5544 | 1.5520 | 0.1634 | 0.1716 | 9/10 | 7/10 | 0.0318 |

At n=1,000, the MAR relative risk changed by 0.1508 on average in
absolute terms, compared with 0.0224 for the complete data. Only the
source policy uses hidden values to initialize artificial deletions.
Its imputation and prediction rules also differ. The matching seeds,
inputs and deletion masks control the design. Different proposals
consume randomness in different orders. The separate [fixed-state
checks](scientific_audit.md#fixed-state-replay-on-the-original-datasets)
address attribution for the predictive equations.

In Scenario 3 at n=3,000, both averages were about 0.05 above the
target. Mean interval width was 0.5198 versus 0.2925 and coverage
was 9/10 versus 7/10. With ten replicates one observation changes
the empirical coverage by ten percentage points. There is no
consistent ordering of RMSE across sizes. A single chain and 81
retained effects per fit leave R-hat unavailable and all 218 fits
flagged for limited effective sample size. The 156,592 summed fit
seconds (43.50 hours) include overlapping workers. Maximum recorded
worker RSS was 382.6 MiB. These runs establish execution at the
specified computational budget. Convergence and paper-level
reproduction remain open.

## Verification and report locations

Open these files under `$CDP_HOME/comparisons`. Their identifiers
are recorded in [evidence.yaml](evidence.yaml).

* `overview-20261220T184006Z-a794aed9508f4a6f/report.md` links
  to 18 evidence files. Recomputed all 18 SHA-256 values against
  `evidence.json`. The 537 distinct run IDs in the accounting
  table total 54.05 fit hours over 3 h 39 min from the first
  start through the final completion. This includes repeated
  analyses of the same data. It excludes quick examples, recovery
  controls, independent replays, the API comparison and test time.
* `effects-20261220T183942Z-b9867955c6884486/index.html` is
  an offline interactive view with 19 panels. It contains the 105
  four-chain fits, 218 original-size comparisons and 20 four-variable
  Sim-7 comparisons. A byte-level decode of 583 effect arrays matched
  all 698,238 values to the corresponding 353 stored posteriors.
  A headless Chromium check exercised 384 selections and 709 links,
  checked the tooltips and rendered desktop and phone layouts. No
  JavaScript exception or horizontal overflow was observed. The log
  and screenshots are in `$CDP_SCRATCH/report-browser-pZw33dCc`.
* `integrity-20261220T183754Z-60d0c8fc9bb34773/verification.json`
  records the [store check](../scripts/check_store.py). All 77 source
  blobs, 28 Python source archives, 555 completed CLI fits, 2,432
  checkpoint generations across 1,216 chains and 77 published batches
  passed. Each run ID occurred in exactly one batch. There were no
  pending batches or integrity failures. Eighteen additional CLI fits
  beyond the accounting table are examples and recovery checks.
  The interrupted attempts and the reference comparison failures
  remain available even though their final run statuses differ.
