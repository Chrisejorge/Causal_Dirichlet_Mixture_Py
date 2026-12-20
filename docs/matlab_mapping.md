# MATLAB to Python map

Inspected the [pinned tree](https://github.com/Chrisejorge/Causal_Dirichlet_Mixture/tree/bf375b7f8d2eeb2d262246a67f4f1b4fdc77d059)
including the common and differing executable sections of the two assignment
functions, two effect functions and three workflow functions. The following
map accounts for the 59 .m files. The MATLAB source stays outside this tree.
Names at left omit .m. Python paths are relative to src/cdp.

| MATLAB files | Python responsibility |
|---|---|
| run_scen1, run_scen1_mar, run_scen3 | cli.py, experiments/configuration.py, experiments/runner.py, configs/experiments |
| scen1_BinaryOutcome, scen1_BinaryOutcome_WithMAR, scen3_ContinuousOutcome | data/preprocessing.py, model.py, inference/sampler.py, experiments/datasets.py |
| initpath, setup_clusters | Installable src package, ProcessPoolExecutor per independent fit, single-threaded BLAS |
| clusters/computeclusnum, computenuminclus | clustering/state.py updates counts on each move and recomputes them independently in validate |
| clusters/init_cluster_hclus, init_cluster_kmeans | clustering/initialization.py uses Ward or recursive k-means |
| clusters/update_cluster_binary, update_cluster_continuous | clustering/assignment.py shares the four branches, likelihood factorization and paired proposals |
| concentration/update_alpha_theta, update_alpha_psi, update_alpha_omega | clustering/concentration.py implements Eqs. 4.17, 4.18, 4.23 |
| parameters/get_gamma_coeff_mat, get_mean_param_mat, get_pi_param_mat, get_var_param_mat | State slots and parent arrays, effects/integration.py gathers compact occupied rows |
| parameters/init_beta_params_bern, init_beta_params_norm, init_gamma_params | distributions/priors.py and inference/gibbs.py |
| parameters/update_beta_coeff_bern, update_betas_bern, update_gamma_coeff, update_gammas | inference/metropolis.py and the per-node loop in inference/gibbs.py |
| parameters/update_binarycovs_params, update_continuouscovs_params, update_covs_mean, update_covs_variance | distributions/bernoulli.py and gaussian.py, leaf loop in inference/gibbs.py |
| parameters/update_sigma2s_betas | distributions/gaussian.py gives separate independent, scaled, and MATLAB formula choices |
| likelihood/computeloglike_binary, computeloglike_continous | inference/gibbs.log_likelihood conditions on the current labels and completed X |
| missing/update_missing | inference/imputation.py, explicit synthetic mask generation in experiments/datasets.py |
| effect/compute_effect_binary, compute_effect_continuous | effects/integration.py and effects/estimators.py |
| effect/compute_psi_rd_stats, compute_psi_rr_stats | effects/estimators.summarize and experiments/comparison.py |
| utilities/binsgeq, catrand | distributions/base.py and NumPy categorical sampling |
| utilities/expit, expit2, generate_expitTable, log1m, logbernpdf | Stable log-sigmoid, log1p and Bernoulli functions. The unused interpolation table has no runtime dependency |
| utilities/logdet, logmvnpdf, lognormpdf, sinvchi2rand | Gaussian log densities, Cholesky solves, inverse chi-square simulation. Constants of the symmetric MH proposal cancel |
| visulization/plot_alpha_omega, plot_alpha_psi, plot_alpha_theta, plot_loglike, plot_psi_rd, plot_psi_rr, plot_yclusNum, plot_yclusNum_hist | diagnostics/plots.py adds per-chain histograms and treatment and covariate counts |

## Behavioral boundaries

* The MATLAB labels are one-based within a parent. Each Python node has a
  zero-based ID unique at its depth, a parent ID, a count and a parameter
  slot. An inactive ID is recycled only after its count becomes zero.
  Full snapshots remap the active IDs to contiguous positions.
  See [the snapshot example](results.md#full-state-snapshots) to recover
  parameters for a subject at one retained draw.
* The original .mat workspace files are replaced by small NumPy and JSON
  files, manifests, generation checksums and a trace figure. The saved seed
  file is preserved with the reference. Its seed is 2659232. Python uses
  explicit PCG64 streams and derives independent seeds for each dataset
  and chain. A fixed Python seed does not reproduce MATLAB's random stream.
* `configs/experiments/paper_*.yaml` cover all supplied sizes and ten IDs per
  size. The three MATLAB run scripts select just one size at a time (100,
  100 and 1000). The sample count and inclusive effect schedule are preserved.
  See [the audit](scientific_audit.md) for modeled discrepancies.
* The paper settings are computational budgets. The original 84-covariate
  file format, populations in the thesis, and finite sample draws must be
  distinguished. No claim of exact numerical parity with MATLAB is made.
