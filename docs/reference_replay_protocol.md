# Fixed-state reference replay

This is a supplementary numerical check defined after the original
launcher comparison and the small Octave fixtures. Those studies motivated
this check. Their results are known. The original archived protocol
and all fitted states remain fixed. No prediction or likelihood from
this replay was evaluated before this plan was written.

Use **all 58** final states, at iteration 10,000, of the single-chain
launcher-size fits in the study ledger. There are 10 complete and 10
masked binary datasets at n=100 and 9 continuous datasets at n=1000,
each under both Python policies. Exclude only the already identified
truncated data. Do not substitute a fit on failure.

1. Check the final checkpoint hash, configuration, data identity, trace and
   state invariants. Restore observed X from the original input, saved
   column order and scaling. Restore unavailable entries only from the
   final imputation state. Translate Python slots to the reference's local
   one-based labels. Compare every occupied node count exactly with the
   unmodified reference functions. Evaluate the unmodified likelihoods in
   GNU Octave and compare with the recorded end-of-sweep log likelihoods.
   Use absolute tolerance 1e−8 plus 1e−10 times the absolute reference
   value. Record discrepancies, including effects of epsilon.
2. Evaluate the reference effects with 1,000 new predictive observations
   per fit. Use the chain's reconstructed prior integrals under its own
   model, including the 10,000 prior treatment draws. For validated
   continuous Y the common prior outcome prediction is the exact linear
   mean. Use Octave twister and gamma states seeded with 20261220 plus
   the one-based ordinal in sorted batch-label, replicate order. Use
   temporary effect functions with only the previously tested count-column
   preallocation and a final export of the numerical intermediates after
   computing the results. Record hashes of both versions and verify an
   unchanged source tree.
3. Capture the simulated labels, X values, path parameters and conditional
   predictions. Compare every per-X prediction at t=0 and t=1 and both
   marginal contrasts where applicable to Python's multiplication formula
   on exactly those paths and prior integrals. Require absolute error at
   most 1e−9 plus 1e−8 times the absolute Octave value. Any missing or
   non-finite reference output fails that comparison. Retain all failure
   evidence. Do not widen tolerances after viewing results.
4. Change multiplication to division, retaining the simulated counts and
   all generated values. Then switch to the fitted partition and counts,
   retaining X, prior integrals and division. Report mean signed and
   mean absolute within-state changes for each step by workflow and
   originating policy. There is no predicted direction or agreement
   threshold for these deliberate changes. For any failure, report it
   separately from changes calculated on comparable results.

These counterfactual calculations are conditional on one fitted state
per fit and on common simulated X. They isolate two choices in the
integrand. They do not test the distribution of generated X, the complete
sampler, MATLAB runtime behavior or posterior coverage. The newly drawn
predictive values are not expected to reproduce the earlier saved draws.
