# CDP mathematics

References and the alternative conventions are in [the audit](scientific_audit.md).
Use binary T, design A = (1,T,X) and B = (1,X). X is internally reordered
binary first and continuous columns are standardized with observed sample SD.
For local parameters on a path (j,l,h) the subject likelihood is

$$F_Y(y|A,\theta_j) F_T(t|B,\psi_{jl}) \prod_r F_r(x_r|\omega_{jlh,r}).$$

The three nested Dirichlet processes in thesis Eqs. 4.6–8 have shared
concentrations a, b, c at the outcome, treatment and covariate levels.
For n current observations, write u, v, w for occupied counts on one path.
The four path probabilities, before evaluating the data, are

$$\frac{u}{n+a}\frac{v}{u+b}\frac{w}{v+c},\quad
\frac{u}{n+a}\frac{v}{u+b}\frac{c}{v+c},\quad
\frac{u}{n+a}\frac{b}{u+b},\quad \frac{a}{n+a}.$$

In a reassignment n excludes the subject. Divide each of the three types of
new mass over m proposals per eligible parent and multiply each path by the
likelihood. Keep the emptied singleton suffix as one candidate when applicable.
For fixed remaining data, augment the event of a new branch with a uniform
slot and draw all unused parameters from their base measures. The base factors
cancel in the assignment conditional. This explains both the factor 1/m
and why replacing all slots on removal of a singleton changes the transition.

### Optional conditional proposal for a new covariate cluster

The default `new_leaf="prior"` retains all original auxiliary branches.
Under `new_leaf="conditional"`, treat the subject's membership and the
parameters of any singleton leaf it occupies as a block. When the subject
leaves a singleton, remove its omega. Retain an emptied theta or psi in
one auxiliary slot as above. Conditional on any path with a fresh leaf,
the factors containing its parameters are the base measure $H(d\omega)$
and $F_X(x_i|\omega)$. Hence

$$F_X(x_i|\omega)H(d\omega)
 = f_0(x_i)H(d\omega|x_i), \qquad
 f_0(x_i)=\int F_X(x_i|w)H(dw).$$

For every possible new suffix use $f_0(x_i)$ as the allocation likelihood
for X. Retain the other factors and masses, including the original division
among m proposals. For a new omega under an existing psi the m identical
terms simply sum to that branch's mass. Presently occupied leaves still
use their current parameters. On choosing a fresh leaf, draw its parameters
from $H(d\omega|x_i)$ using the one-observation updates below. Drawing that
one independent candidate per row in advance is equivalent because the
selection probabilities do not depend on it. X is fixed throughout an
allocation sweep and may be imputed again only afterward.

This is a blocked transition for the same joint model. It changes the
random numbers consumed and integration variance. The comparison policy
requires the prior proposal. Independent partition and predictive checks
cover both validated kernels. Concentrations and causal estimands are
unchanged. A faster sweep by itself gives no guarantee of faster mixing.

## Parameters

With a logistic link, a symmetric normal random walk uses the change in
$\sum_i \log\operatorname{expit}((2y_i-1)A_i\beta) -
\|\beta-\beta_0\|^2/(2V)$ for log acceptance, similarly for T.
Beta and gamma centers are pooled regression estimates, V defaults to 4.
The default proposal increment is $0.1z$ for independent standard normal
$z$. The optional preconditioned proposal for a d-column design D uses
$LL^T=I/V+D^TD/4$ and increment $sL^{-T}z/\sqrt d$. The curvature bound
comes from $p(1-p)\leq 1/4$. Its covariance is fixed during each conditional
regression update, so forward and reverse proposal densities cancel. The
design is reconstructed after the next allocation or imputation.

Binary leaf probability has posterior Beta(a0 + successes, b0 + failures).
For a continuous leaf with r observations, $k=c_0+r$,
$m=(c_0\mu_0+r\bar x)/k$ and $d=\nu_0+r$, draw

$$s^2=\frac{\nu_0\tau_0^2+\sum_i (x_i-\bar x)^2+
 c_0r(\bar x-\mu_0)^2/k}{\chi^2_d},\qquad
 \mu\mid s^2 \sim N(m,s^2/k).$$

For Gaussian Y, let $P=I/V$ and $s=\sigma^2$.
Under independent $\beta\sim N(\beta_0,P^{-1})$ and
$s\sim IG(a_0,b_0)$, completing the square gives
$Q=P+A^TA/s$, $m=Q^{-1}(P\beta_0+A^Ty/s)$,
$\beta|s,y\sim N(m,Q^{-1})$ and
$s|\beta,y\sim IG(a_0+n/2,b_0+\|y-A\beta\|^2/2)$.
Under $\beta|s\sim N(\beta_0,sP^{-1})$ take
$Q=P+A^TA$, $m=Q^{-1}(P\beta_0+A^Ty)$,
$D=\|y-Am\|^2+(m-\beta_0)^TP(m-\beta_0)$.
Integrating beta yields $s|y\sim IG(a_0+n/2,b_0+D/2)$, then
$\beta|s,y\sim N(m,sQ^{-1})$. IG uses shape and scale, the reciprocal
gamma uses shape and rate. Use triangular solves.

For Gamma(shape A, rate B) concentrations draw $e\sim Beta(1+a,n)$.
Set $r=B-\log e$. Choose shape $A+k$ with probability
$(A+k-1)/(A+k-1+nr)$, otherwise $A+k-1$, rate r.
Within lower levels use each parent size $u_j$ and total child count K.
Draw independent $e_j\sim Beta(1+\alpha,u_j)$ and
$z_j\sim Bernoulli(u_j/(u_j+\alpha))$. The posterior gamma has shape
$A+K-\sum z_j$ and rate $B-\sum\log e_j$ (Eqs. 4.17–23).

## Optional Gaussian parent move

The move in [clustering/blocks.py](../src/cdp/clustering/blocks.py) is an
additional transition for a continuous outcome under the validated policy.
It is disabled by default and has no MATLAB counterpart. With
`parent_move_interval=L`, immediately after ordinary allocations every L
sweeps, choose one occupied treatment cluster uniformly, conditioning on
the partition of subjects into those clusters. Reassign the entire group
to an outcome cluster. This can change a partition even if individual
subjects are tightly associated with their covariate clusters.

To verify the move, multiply the exchangeable partition probabilities
of the root CRP and each treatment CRP. If there are K roots of sizes
$n_j$ with $k_j$ treatment children of sizes $n_{jl}$, their product is

$$\frac{\Gamma(a)a^K}{\Gamma(n+a)}
  \prod_j\left[\Gamma(n_j)\frac{\Gamma(b)b^{k_j}}
                                      {\Gamma(n_j+b)}
  \prod_l\Gamma(n_{jl})\right].$$

When treatment groups stay intact, the factors in $b^{\sum k_j}$,
all $\Gamma(n_{jl})$, the lower-level partition probabilities, and the
likelihoods for T and X are constant. Hence one factor per occupied
root remains, $g(u)=a\Gamma(b)\Gamma(u)/\Gamma(u+b)$.
Remove the chosen group of size r from the parent partition. For any
occupied root of remaining size u, the prior weight is $g(u+r)/g(u)$.
The new-root weight is $g(r)$ divided over the m variance proposals.
Retain a removed parent's noise variance in one slot if it had no other
children. Selection of the treatment group is uniform in both directions,
since the number of these groups never changes in this move.

For each candidate noise variance s integrate the regression coefficients
analytically. Write $v=V$ for the independent prior and $v=sV$ for the
scaled prior. With $Q=I/v+A^TA/s$ and posterior mean m from the Gaussian
update above, define $M(D,s)$ as the marginal Gaussian density on a set
of data D with design A, response y and d coefficient columns. Its log is

$$-\tfrac12\left[|D|\log(2\pi s)+d\log v+\log |Q|
+\|y-Am\|^2/s+\|m-\beta_0\|^2/v\right].$$

Use Cholesky factors of Q. Multiply the existing-root mass by
$M(D\cup G,s)/M(D,s)$ for the chosen group G and each auxiliary mass by
$M(G,s)$. Empty D has marginal density one. Draw the new parent using
these log weights, update root counts, links and all affected row labels,
and draw the Gaussian regression parameters **immediately**. No stale
coefficient may be used between marginalizing beta and drawing it again.
The selected group retains all its treatment and covariate parameters.
These steps leave the joint posterior invariant. They do not guarantee
that lower-level cluster structure will mix well.

## Optional treatment parent move

On the validated policy with either type of outcome,
`treatment_move_interval=L` selects a covariate leaf uniformly every L
sweeps. Its subjects stay in the same outcome group. All other leaves
also keep their outcome groups. Only the treatment parent of this leaf
may change. Selection of a leaf is uniform in both directions. As in
the Gaussian derivation above, the prior factor for each occupied
treatment group of size u is now
$g(u)=b\Gamma(c)\Gamma(u)/\Gamma(u+c)$. There is only one new-group
case because all regression parameters are integrated.

Use the [Pólya–Gamma identity of Polson, Scott and Windle](https://arxiv.org/abs/1205.0310).
For the observations in this outcome group let $\eta_i=B_i\gamma$ with
the current treatment parent, and $\kappa_i=t_i-1/2$. Draw independent
$w_i\mid\eta_i\sim PG(1,\eta_i)$ by the Devroye method with the chain
generator. For a candidate assignment, its augmented treatment likelihood
uses factors proportional to

$$\exp(\kappa_i\eta_i-w_i\eta_i^2/2)
\ \propto\ \exp[-(\kappa_i/\sqrt{w_i}-\sqrt{w_i}B_i\gamma)^2/2].$$

The omitted constants depend only on fixed responses and weights.
Each partition uses these observations exactly once. Integrate gamma
with the same Gaussian calculation as above, using unit noise variance,
design $\sqrt{w_i}B_i$, pseudo-response $\kappa_i/\sqrt{w_i}$ and the
normal treatment prior. For each possible parent multiply the prior
ratio by the integrated likelihood ratio. Then draw the parent, redraw
all treatment coefficients in the affected outcome group conditional
on the weights, and discard the weights. Ordinary logistic MH follows.
The recorded treatment acceptance rate counts MH attempts only.

The [optional blocks dependency](https://pypi.org/project/polyagamma/)
provides PG draws. A completed sweep contains no auxiliary weights. The
checkpoint records the generator state and dependency version. The
default interval is zero. This move cannot split or merge covariate
leaves, and cannot by itself move a subject between outcome groups.

## Imputation and causal functionals

For one missing coordinate the log target is the sum of log densities for
that covariate, observed T and observed Y on the path, since other covariate
densities cancel. Normalize the two possibilities for a binary coordinate,
or use the log-target change with a symmetric normal random walk for a
continuous one. The assumed missingness process must be ignorable.

Sample predictive paths using the four masses above with n fitted subjects.
Draw X from the path or its base for new leaves. For each sampled x and each
t, multiply the path masses by $F_T(t|x) F_X(x)$, using prior predictions
on each new part, then sum by outcome j and normalize across j including
the new outcome. Average the corresponding outcome means with those weights
(Eq. 4.25). The X base density is a product of Bernoulli(a0/(a0+b0)) and
Student t with df $\nu_0$, location $\mu_0$ and scale
$\tau_0\sqrt{1+1/c_0}$. Prior logistic expectations use Monte Carlo.
The linear expectation follows from the prior center. Average each treatment's
predictions across the same sampled X to get $m_1,m_0$. Each posterior draw
gives ATE (binary RD) $m_1-m_0$ and binary RR $m_1/m_0$.
This targets population effects under consistency, positivity and conditional
exchangeability given the measured baseline covariates. These assumptions
cannot be established by trace diagnostics.
