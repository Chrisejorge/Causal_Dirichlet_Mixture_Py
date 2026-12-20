# Sensitivity to calculating the control probability

Follow-up to [fixed-state replay](reference_replay_protocol.md). The first
replay recorded 29 discrepancies among 116,000 conditional predictions,
all in the control column of 16 Scenario 3 states. The largest absolute
discrepancy was about 0.531 in ID 3 from the validated policy. Every
terminal likelihood and count comparison passed. The following check
was defined after those results and before trying the changed expression.

The reference code in effect/compute_effect_continuous.m:266–273 takes
one minus a double-precision probability for the occupied treatment
clusters. At very positive logits this can round to zero, even if a
small probability has a substantial relative contribution to the final
mixture. Test this explanation for the full discrepancy.

1. Repeat all 58 states, seeds, draws and tolerances as registered, with
   one additional change in the two temporary Octave effect functions.
   Compute the occupied control probability as expit of the negated
   treatment logit. Do not change the prior complement or any other
   numerical formula. Require bitwise equality of sampled paths, parameters,
   covariates, counts and treated numerators and denominators between
   the two runs. Compare the control predictions with the same Python
   implementation under the unchanged thresholds. Report all new and old
   failures and the largest impact on the marginal effects. A surviving
   disagreement counts against the explanation.
2. For the single largest original discrepancy, calculate the control
   mean independently with at least 45 decimal digits of working precision
   and direct density products, using the same fitted parameters, predictive
   sample and supplied prior terms. Preserve the multiplication, simulated
   counts, epsilon and prior draws. Compute the control probability directly
   as 1/(1+exp(logit)). Require agreement with Python within absolute 1e−9
   plus relative 1e−8. Show how much normalized weight was assigned to
   components whose reference control probabilities rounded to zero or
   suffered severe relative error. No smoothing or omission of observations.

The Python package and the reference repository remain unchanged. This
targets one rounding mechanism. It is distinct from the choice of
denominator, fitted versus simulated counts and the posterior comparison.
