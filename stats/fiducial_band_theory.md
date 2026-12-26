# Rank-space fiducial ROC bands: construction, guarantees, and next theory

*Working theory, 2026-09-06; §§6.6 and 12.1a added 2026-11-10; Propositions
6a, 9c, 9d, 12i and the explicit M3 composition added 2026-11-16 from the
method specifications ([`fiducial_band.md`](fiducial_band.md),
[`ell_band.md`](ell_band.md)). Companion to the
[method assessment](next_method_ideas.md), the
[research record](research_record.md) (all measurements), and the
[Python implementation](../src/studroc_paper/methods/fiducial_band.py).
This document describes the current construction and separates what we can
prove from what still needs calibration. It does not change the implementation.*

The method has a sound first-order rationale: independent Dirichlet
spacings reproduce both classes' empirical-process uncertainty, and the
rank trim becomes a studentized Gaussian simultaneous band on a regular
interior interval. Full-curve honesty fails even for fixed continuous score laws.

For method selection, [pure ELL](ell_band.md#31-coverage-guarantees)
provides the finite-sample distribution-free guarantee. The localized
[hybrid](hybrid_band.md#37-simulation-evidence) remains a practical
choice with strong observed coverage and useful width across the main
suite. The examples below test the limits of a universal guarantee.
The [continuous ramp](hybrid_band.md#a-continuous-ramp-at-auc-90)
illustrates how often a band can miss by a very small amount.

## A common experiment for the rank bands

Take negatives uniform within two disjoint intervals with weights $q$ on
the higher and $1-q$ on the lower. Put positives uniformly in the gap.
Write $n=n_0$, $m=n_1$, $0<q<1$. Then $R(t)=1_{t\ge q}$ including
equality by the quantile convention. The rank experiment reduces to
$D\sim{\rm Bin}(n,q)$, the number of negatives above all positives.
A monotone band covers iff $L(t)=0$ everywhere before $q$ and $U(q)=1$.
Thus simultaneous coverage reduces to inversion of a single count.

| Method | What controls the jump |
|---|---|
| [Fiducial](fiducial_band.md) | Both boundary contacts switch at index $D$. Strict coverage tends to zero. |
| [Path-tail](path_tail.md) | Full brackets give Clopper–Pearson here. A partial jump followed by a terminal jump instead has three dependent checks. |
| [Hybrid](hybrid_band.md) | The right mask expands around $D$. Splitting the positives into two blocks disconnects this protection from the first jump and forces limiting miss probability at least one half. |
| [ELL](ell_band.md) | Continuum inversion gives a binomial interval at the negative local level. Positive calibration drops out. |
| [Frey](frey_band.md) | Inversion reads just two negative bounds. Optimizing for perfect separation alone can leave this interval vacuous. |

The most useful additions developed here are:

- a distribution-free integrated-width bound for full gap bracketing (§3.1);
- exact empirical-ROC moment identities, and a sharp asymptotic bound on
  directional imbalance (§§4, 6);
- a second-order smoothing heuristic for the raw tube's over-coverage,
  supported by experiments with a depth computed from smoothed draws;
  its remainder control and cutoff-rate argument remain open (§6.6);
- precise coverage-transfer and hybrid inequalities (§8);
- missing-mass lower bounds showing what an honest band must leave open (§9);
- exact, interpretable alternatives to the hybrid's empirical cut-point
  margins, including an optimality statement with a specified scope (§10);
- an exact identity between full-bracket inclusion probability and rank
  likelihood, identifying the conditional calibration gap (§12.5);
- a computable finite-sample honest outer inversion allowing arbitrary
  monotone completions, and convergent likelihood bounds for refining it
  (§§12.6–12.7). These are conservative alternatives, not a validity
  theorem for the production trim;
- M3 written as a bracket hull over an auxiliary set fixed in advance, an
  exact generalization to curved class regions, and a necessary support-function
  bound interpreted through a Gaussian width approximation (§12.1a);
- a tail bound for the completed right gap and vanishing coverage
  for growing Monte Carlo budgets (Corollary 9c.1);
- M3's edges as explicit index gathers, a finite-sample bound of
  $1-\sqrt{1-\alpha}$ on each directional miss, the one-sided bands that
  follow from it, and M3's closed form on the separated path
  (§12.1, Propositions 12i and 9d).

**Status.** “Exact” means a finite-sample or deterministic statement under
its explicit assumptions. “Asymptotic” means a limit under the stated
regularity conditions; proof outlines are identified. “Heuristic” means a
mechanism or design proposal, not a coverage guarantee. “Empirical” means a
measurement on the cited experiments. “Honest” means coverage at least
$1-\alpha$ throughout a stated distribution class; “calibrated” additionally
means coverage is close to that level.

## 1. Target, conventions, and error events

There are independent samples
$X_1,\ldots,X_{n_0}\sim F$ (negatives) and
$Y_1,\ldots,Y_{n_1}\sim G$ (positives), iid within each class. Larger scores
indicate positives. The scoring rule is fixed independently of these
evaluation observations. Unless stated otherwise, $F,G$ are continuous;
they need not have densities, finite moments, or common support.

Define
$$
 Q_F(u)=\inf\{x:F(x)\ge u\},\qquad
 R(t)=1-G(Q_F(1-t)).
$$
Use $Q_F(0)=-\infty$; at $u=1$ retain the actual upper support endpoint,
possibly $+\infty$. Thus $R(1)=1$, but $R(0)$ can be positive. Even
continuous score distributions can produce jumps in $R$ when $F$ has
support gaps. A full-curve theorem cannot silently impose continuity of
$R$, or force the upper band to zero at FPR zero.

For a band $B=[L,U]$, write
$$
 \begin{aligned}
 V^-(B;A)&=\{\exists t\in A:R(t)<L(t)\},\\
 V^+(B;A)&=\{\exists t\in A:R(t)>U(t)\},\\
 V(B;A)&=V^-(B;A)\cup V^+(B;A).
 \end{aligned}
$$
The minus sign means **truth below the lower edge**, not a downward
estimation error. Omit $A$ for $[0,1]$. Coverage is
$1-q_R(B)$, where $q_R(B)=P_R(V(B))$ includes the procedure's independent
Monte Carlo randomization. Both directional events can occur in one
replicate.

The width criterion is
$$
 W(B)=\int_0^1\{U(t)-L(t)\}\,dt.
$$
Pointwise and maximum width remain useful, but are different objectives.

**Grid-to-continuum coverage. [Exact]** On an increasing grid
$0=t_0<\cdots<t_K=1$, extend the lower edge from the grid point to the left
and the upper edge from the point to the right. For
$t\in(t_k,t_{k+1})$ this gives
$L(t)=L(t_k)$ and $U(t)=U(t_{k+1})$. Coverage at every grid point then
implies coverage everywhere, including for a discontinuous $R$.
Linear interpolation of the edges does not have this implication.
Reported numerical integrals must specify which extension they integrate.

For the conservative extension, the area is exactly
$$
 W_{\rm step}=\sum_{k=0}^{K-1}(t_{k+1}-t_k)
             \{U(t_{k+1})-L(t_k)\}.
$$
The main simulation suite instead reports trapezoidal integration of grid
widths. The continuum M3 composition before grid sampling is a third
representation, with its own area (Proposition 9d). The suite excludes both
endpoints from coverage diagnostics and counts a violation only when the
TPR exceedance is greater than $10^{-6}$; the exact coverage statements here
use the strict, full-curve criterion with zero tolerance.

## 2. What rank invariance does—and does not—give

**Proposition 1 (the rank experiment). [Exact]** Put
$U_i=1-F(X_i)$ and $W_j=1-F(Y_j)$. Then
$$
 U_i\sim\operatorname{Unif}(0,1),\qquad P(W_j\le t)=R(t).
$$
Consequently the merged class labels in descending score order have the
same law as labels obtained by merging ascending draws from
$\operatorname{Unif}(0,1)$ and $R$.

*Proof.* Apply the continuous probability integral transform to $X_i$.
For $Y_j$, the event $F(Y_j)\ge1-t$ starts at $Q_F(1-t)$, giving the
displayed identity. A flat interval of $F$ can collapse several positives
to one placement value, but almost surely contains no negative observation;
the collapsed positive block does not alter the class-label ordering.
The endpoint conventions in §1 give the same identity at zero and one. $\square$

**Proposition 2 (invariance, not a coverage pivot). [Exact]** For untied
samples considered modulo permutations within each class, the merged
label sequence $\Lambda$ is a maximal invariant under strictly increasing
score transformations. A rank-only procedure therefore has coverage
$\mathcal C(R,n_0,n_1)$ independent of which score representation generates
$R$. It need not have the same coverage for two different curves.

This reduction removes irrelevant score geometry. It does **not** remove
the unknown ROC shape. “Works for heavy tails” must mean works for the ROC
shapes those tails induce, not that score-scale invariance proves honesty.
In particular, equal AUC does not imply equal sampling or coverage laws.

**Proposition 2a (ties, with an explicit estimand). [Exact reduction]** Attach
independent continuous uniform auxiliary variables to observations and
order lexicographically by score and auxiliary variable. Thresholding this
augmented score randomizes within every original score atom. Its ROC has
the linear tie segments of randomized threshold rules, and its AUC is
$$
 P(Y>X)+\tfrac12P(Y=X).
$$
This produces a continuous ordering experiment to which the rank
construction and exact continuous-score arguments apply. Its validity
claims concern this randomized ROC.

The production random tie option implements this idea. Deterministic
“even” tie placement has no theorem here. Breaking ties by class changes
the estimand; it is not an interchangeable computational shortcut.

## 3. The cloud, specified without hidden distributional assumptions

Sort the merged sample in descending score order. For one auxiliary draw:

1. Independently generate
   $S^0\sim\operatorname{Dirichlet}(1^{n_0+1})$ and
   $S^1\sim\operatorname{Dirichlet}(1^{n_1+1})$.
2. Let $u_i=\sum_{r=1}^iS^0_r$ and
   $v_j=\sum_{r=1}^jS^1_r$, with sentinels
   $u_0=v_0=0$, $u_{n_0+1}=v_{n_1+1}=1$.
   The $i$th negative owns FPR coordinate $u_i$; the $j$th positive owns
   TPR coordinate $v_j$.
3. On each axis separately, locate other-class observations in the gaps
   determined by their merged ranks. If $r$ such observations occupy a
   gap, give them sorted iid uniform fractions of its probability mass.
4. Join all resulting ordered coordinate pairs, together with $(0,0)$
   and $(1,1)$, by straight lines. Evaluate this curve $\widetilde R$
   on the requested grid.

Repeat independently $M$ times conditional on the observed labels.
The two axis completions are independent. They are not draws from a
uniquely identified joint conditional law of the two population CDFs.

**Raw endpoint limitation. [Exact]** Every polyline has
$\widetilde R(0)=0$, so its raw pointwise upper envelope also has value
zero there, for any $M$. It cannot cover a truth with $R(0)>0$.
Corner allowances or unrestricted endpoint brackets are therefore
essential for the full distribution class, not cosmetic corrections.

**Proposition 3 (what the Dirichlet law establishes). [Exact]** For a
continuous CDF $H$, its values at its own ordered sample have the joint law
of uniform order statistics:
$$
 (H(Z_{(1)}),\ldots,H(Z_{(n)}))
 \overset d=(A_1,\ldots,A_n),\quad
 A_i=\sum_{r=1}^i S_r,\quad S\sim\operatorname{Dirichlet}(1^{n+1}).
$$
Writing $m=n+1$, for $i\le j$,
$$
 A_i\sim\operatorname{Beta}(i,m-i),\quad
 EA_i=i/m,\quad
 \operatorname{Cov}(A_i,A_j)=\frac{i(m-j)}{m^2(m+1)}.
$$
The two classes' true spacing vectors are independent **unconditionally**.

These are exact sampling pivots. They are not the conditional distribution
of the unknown truth given the merged labels. Observing cross-class ranks
constrains the true spacings in an $R$-dependent way. A fresh independent
Dirichlet pair is a fiducial device, not an exact conditional resample of
that unknown pair.

Nor does this proposition determine the CDF between consecutive
observations, especially in either end gap. Uniform completion is an
additional choice. Its exchangeability allocates equal *expected* shares
to rank subintervals; it can behave like local linearity in probability
coordinates, but it does not impose constant likelihood ratio in each
realized draw.

**Proposition 3a (spacing size and endpoint limits). [Exact and asymptotic]**
For $D_n=\max_{1\le r\le n+1}S_r$,
$$
 ED_n=\frac{H_{n+1}}{n+1},\qquad
 P(D_n>d)\le(n+1)(1-d)^n,\quad 0\le d\le1,
$$
where $H_m=\sum_{r=1}^m1/r$. The exact CDF is
$$
 P(D_n\le d)=\sum_{j=0}^{n+1}(-1)^j
       {n+1\choose j}(1-jd)_+^n.
$$
The expectation follows by integrating this inclusion–exclusion formula;
the probability bound is a union bound over Beta$(1,n)$ spacings.

Writing $S_r=E_r/\sum E_s$ with iid Exp$(1)$ variables gives
$$
 D_n=O_p(\log n/n),\qquad
 (n+1)D_n-\log(n+1)\ \Rightarrow\ \text{Gumbel},
 \qquad nS_{\rm end}\Rightarrow\operatorname{Exp}(1).
$$
The Gumbel CDF is $\exp(-e^{-x})$. The sum normalization changes the
centered maximum by $o_p(1)$. Any fixed collection of distinct rescaled
spacings becomes independent exponentials. At finite $n$, the two end
spacings are not independent:
$$
 P(S_{\rm first}>x,S_{\rm last}>y)=(1-x-y)_+^n.
$$

For $M$ auxiliary draws, a simultaneous bound within one class is
$$
 P_*\!\left\{\max_{b,r}S_{b,r}>
  1-\left(\frac{\eta}{M(n+1)}\right)^{1/n}\right\}\le\eta.
 \tag{3.1}
$$
Here and below $P_*$ denotes probability conditional on the data.

### 3.1 Full gap bracketing: remove the completion choice at small area cost

Fix a spacing pair. Let $p_i$ be the number of positives preceding the
$i$th negative in descending score order, and set
$p_0=0$, $p_{n_0+1}=n_1$. For $t\in(u_i,u_{i+1})$ define
$$
 r^-(t)=v_{p_i},\qquad r^+(t)=v_{p_{i+1}+1}.                 \tag{3.2}
$$
These are the extremal bounds allowed by monotonicity and the two sets of
own-class anchors. At an anchor use the corresponding one-sided limits
to bracket both conventions; at $t=1$ set both edges to one.

Every monotone completion consistent with these anchors, including the
production polyline, lies in this bracket. The brackets allow jumps;
they need not be realizable by a single continuous completion attaining
both edges everywhere. This is an outer set, which is what coverage needs.

**Proposition 3b (universal area bound). [Exact; derived here]** Let
$d_0=\max S^0_i$ and $d_1=\max S^1_j$. Then, for every merged label path,
$$
 \boxed{\quad
 \int_0^1(r^+-r^-)\,dt\le d_0+d_1.
 \quad}                                                    \tag{3.3}
$$
No regularity of $R$, density ratio, or score tails is required.

*Proof.* The area equals
$$
 \sum_{i=0}^{n_0}(u_{i+1}-u_i)
       (v_{p_{i+1}+1}-v_{p_i}).
$$
View the merged labels as a lattice path through the probability
rectangles of widths $S^0_i$ and heights $S^1_j$. The displayed sum is
exactly the area of the visited rectangles. Charge the starting rectangle
and every rectangle entered by a negative step to its width: their
total is at most $d_1\sum_iS^0_i=d_1$. Charge each rectangle entered by a
positive step to its height: their total is at most
$d_0\sum_jS^1_j=d_0$. These charges exhaust the path. $\square$

For uniform spacings with $n_0=n_1=n$, the ratio of the two sides is
$(2n+1)/(2n+2)$, so the constant cannot be uniformly improved.
Conditional on any observed labels,
$$
 E_*\int(r^+-r^-)
 \le \frac{H_{n_0+1}}{n_0+1}+\frac{H_{n_1+1}}{n_1+1}.       \tag{3.4}
$$
A bracket can have order-one height near a jump and still have
$O(\log n/n)$ expected area. Supremum width and integrated width tell
different stories here.

**Corollary 3c (cost of bracketing an existing cloud envelope). [Exact]**
Retain the **same draw indices** as a curve-based envelope, and replace
each retained curve by its bracket. Let $d_c$ now be the largest class-$c$
spacing among those draws. If $B_{\rm curve}$ and $B_{\rm bracket}$ denote
the respective pointwise hulls, then
$$
 B_{\rm curve}\subseteq B_{\rm bracket},\qquad
 0\le W(B_{\rm bracket})-W(B_{\rm curve})\le2(d_0+d_1).        \tag{3.5}
$$
The same statement holds for a fixed pointwise order-statistic tube:
use the same order index for curves and bracket edges.

*Proof.* Equation (3.2) gives
$r_b^+(t)\le r_b^-(t+d_0)+d_1$, extending monotone curves by zero below
zero and one above one. Hence
$$
 r_b^+(t)\le c_b(t+d_0)+d_1,\qquad
 r_b^-(t)\ge c_b(t-d_0)-d_1.
$$
Taking maxima, minima, or the same order statistic preserves the
inequalities. The integral of a bounded monotone function changes by at
most $d_0$ under this shift. Each edge therefore costs at most $d_0+d_1$.
$\square$

Together with (3.1), this yields a high-probability added-area bound of
order
$$
 O\!\left(\frac{\log(Mn_0/\eta)}{n_0}
          +\frac{\log(Mn_1/\eta)}{n_1}\right).
$$
These area bounds concern the underlying continuous-index envelopes.
Conservative reporting-grid extension with maximum mesh $h$ adds at most
$2h$ to the area of a monotone-edged band: at most $h$ for each edge's
one-sided step approximation. Thus (3.3) and the added-area bound (3.5)
remain valid for the respective reported grid bands with an extra $2h$
on the right. On the native grid, $h=1/n_0$.

This is an upper bound, often loose. It is not a uniform coverage theorem
for the bracketed fiducial tube. Re-trimming the bracket cloud can change
the retained set or rank index and loses this particular containment
guarantee.

**Regular-interior comparison. [Asymptotic; proof outline]** If $R$ is
Lipschitz on a neighborhood of a fixed interior interval and the class
sizes are comparable, the completion diameter there is
$O_p(\log n/n)=o_p(n^{-1/2})$. Indeed, the largest true negative probability
gap is $O_p(\log n/n)$; bounded ROC slope bounds its positive probability
mass at the same order. A binomial tail bound controls how many positives
it contains, and exponential-sum bounds control their total auxiliary
positive spacing. The end pieces are treated on the enlarged interval.
This also gives conditional negligibility in probability.

The argument must count *all* positive spacings crossed by a negative gap.
A negative gap can contain many positives; a one-positive-spacing
supremum bound is false. For a Hölder-$\beta$ ROC the corresponding route
gives a leading $O_p((\log n/n)^\beta+\log n/n)$ bound; $\beta>1/2$
makes completion negligible at the root-$n$ scale. Jumps invalidate that
supremum conclusion, but not (3.3).

The finite-grid bracket, sorted-uniform completion, and interpolation are
measurable functions of labels and continuous auxiliary variables.
Rational evaluation points determine suprema for their monotone
one-sided extensions. These observations avoid a selection-measurability
gap in the process arguments.

## 4. Exact empirical moments and what they say about direction

Use the production native grid $t_k=k/n_0$. For $k<n_0$, let
$\widehat k_k$ count positives above the $(k+1)$th largest negative, and
set $\widehat R(t_k)=\widehat k_k/n_1$. At $k=n_0$, set
$\widehat R(1)=1$. This is an upper empirical staircase convention.

**Proposition 4 (Beta–binomial mixture, not generally Beta–binomial).
[Exact]** With $j=k+1$,
$$
 U_{(j)}\sim\operatorname{Beta}(j,n_0+1-j),\qquad
 \widehat k_k\mid U_{(j)}
       \sim\operatorname{Binomial}(n_1,R(U_{(j)})).
$$
Thus, writing $\bar p=E R(U_{(j)})$,
$$
 E\widehat R(t_k)=\bar p,\qquad
 \operatorname{Var}\widehat R(t_k)
 =\frac{\bar p(1-\bar p)}{n_1}
   +\left(1-\frac1{n_1}\right)\operatorname{Var}R(U_{(j)}).
 \tag{4.1}
$$
This is an ordinary Beta–binomial distribution only when the transformed
success probability has the appropriate Beta law, for example $R(t)=t$.

If $R$ is twice continuously differentiable near an interior $t=t_k$,
$$
 E\widehat R(t)-R(t)
 =R'(t)\frac{1-t}{n_0+1}
  +\frac12R''(t)\frac{t(1-t)}{n_0}
  +o(n_0^{-1}).                                             \tag{4.2}
$$
The first term is the native-grid convention, since
$EU_{(k+1)}=(k+1)/(n_0+1)$; it should not be mistaken for curvature bias.
The second is the usual quantile-jitter curvature effect.

Jensen's inequality also gives
$ER(U)\ge R(EU)$ for a globally convex $R$, with the reverse for concavity.
These are statements about the estimator's mean, not signs of a
simultaneous confidence-band violation. Tail quantiles, completion bias,
and asymmetric allowances still matter.

## 5. The rank trim and its precise finite-cloud content

Let $c_b(t_k)$, $b=1,\ldots,M$, $M\ge2$, be the cloud. Let $J$ be the columns
actually used for trimming. Define inclusive two-sided pointwise ranks
$$
 d_{bk}=\min\{\#a:c_a(t_k)\le c_b(t_k),
               \#a:c_a(t_k)\ge c_b(t_k)\},\qquad
 D_b=\min_{k\in J}d_{bk}.
$$
Ties receive the inclusive count on each side. Sort the $D_b$ increasingly
and take the $(\lfloor aM\rfloor+1)$th value, with the implementation's
clipping to at most $\lfloor M/2\rfloor$; call the result $j$.
Here $a=\alpha_{\rm eff}=1-(1-\alpha)^C$, with default $C=1$.

At every output-grid column form
$$
 L_{\rm raw}(t_k)=c_{(j)}(t_k),\qquad
 U_{\rm raw}(t_k)=c_{(M-j+1)}(t_k),\qquad
 \ell=\frac{j}{M+1}.                                       \tag{5.1}
$$
The raw band is a pointwise order-statistic tube, not necessarily the
pointwise envelope of a selected set of whole curves.

**Lemma 5 (rank/tube equivalence). [Exact]** A draw lies in the tube at
every trim column iff $D_b\ge j$. This remains true with the stated
inclusive ranks.

**Proposition 6 (in-sample content only). [Exact]** At most
$\lfloor aM\rfloor$ cloud draws fail the tube on the trim grid, so its
empirical content there is at least $1-a$.

This does not establish content for a fresh conditional draw, much less
coverage of the population ROC. Also, if $J$ is a thinned grid, the claim
does not extend to all output columns.

**Depth saturation.** For a fixed cloud, $j=1$ is its widest possible
order-statistic tube. If more than $aM$ draws have depth one, changing $C$
over a range can leave the band unchanged. Reducing $M$ is not a monotone
widening operation: it changes the cloud itself. Nor does a finite cloud
missing the truth imply that the truth is outside the support of the
infinite conditional law.

An extreme-rank-length refinement orders the sorted vectors of pointwise
depths lexicographically, breaking minimum-depth ties. It can give finer
content control, but does not solve the credible-to-confidence problem.
On the trim columns $J$, an envelope of curves with $D_b\ge j$ is contained
in the $j$ tube. There is no general reverse inclusion of the tube inside
that curve envelope: different coordinates can be extremized by different
rejected curves. At output columns omitted from $J$, retained curves need
not lie inside the tube at all.

**The production corner allowances.** The upper edge is widened by
$$
 U_{\rm CP}(t_k)=
 \begin{cases}
 \operatorname{Beta}^{-1}_{1-\ell}
       (\widehat k_k+1,n_1-\widehat k_k),&\widehat k_k<n_1,\\
 1,&\widehat k_k=n_1.
 \end{cases}
$$
Then take the running maximum of the larger of this and the raw upper
edge. The lower edge is zeroed where $\widehat k_k=0$, with $L(0)=0$;
the upper endpoint is one.

These operations widen the raw tube and cannot decrease its coverage.
They do **not** independently establish a Clopper–Pearson guarantee for
$R(t_k)$: the threshold is a random negative order statistic, its true FPR
is $U_{(k+1)}$, and $\ell$ was selected using the same data and cloud.
For a fixed threshold selected independently of the positive sample,
and a fixed local error budget, the ordinary binomial argument is exact.
Section 10 uses that distinction constructively.

**Proposition 6a (structure of the reported band). [Exact]** For every label
path, level, and cloud:

1. *Monotone edges.* $L$ and $U$ are nondecreasing on the grid. Pointwise
   order statistics of nondecreasing curves are nondecreasing; the zeroed
   set $\{k:\widehat k_k=0\}$ is an initial segment because $\widehat k_k$ is
   nondecreasing; the upper edge is a running maximum.
2. *Nesting in the level on a common cloud.* $j=D_{(\lfloor aM\rfloor+1)}$,
   clipped, is nondecreasing in $a$. By the argument of Corollary 10c, a
   larger $j$ raises $L_{\rm raw}$, lowers $U_{\rm raw}$ and $U_{\rm CP}$ at
   every column, and the allowances and running maximum preserve the order.
   Bands trimmed from one cloud at $\alpha<\alpha'$ therefore satisfy
   $B_{\alpha'}\subseteq B_\alpha$ pointwise. Bands at different levels from
   *different* clouds need not nest.

Item 2 is why production trims one stored cloud at every requested level: a
family of levels reported for one dataset cannot cross.

## 6. Interior asymptotics, including directional balance

### 6.1 The two empirical processes

**Theorem 7 (regular-interior equivalence and calibration).
[Asymptotic; proof outline with the bootstrap conditions verified]**

Fix $I=[\varepsilon,1-\varepsilon]$. Assume $R$ is continuously
differentiable on a neighborhood of $I$, with $0<R'<\infty$ there,
and $n_1/n_0\to\lambda\in(0,\infty)$. Then, in $\ell^\infty(I)$,
$$
 \sqrt{n_1}(\widehat R-R)\Rightarrow Z,\qquad
 \mathcal L_*\{\sqrt{n_1}(\widetilde R-\widehat R)\}
       \Rightarrow_{\!P}\mathcal L(Z),                     \tag{6.1}
$$
where independent standard Brownian bridges give
$$
 Z(t)=B_1(R(t))-\sqrt\lambda\,R'(t)B_0(t).                  \tag{6.2}
$$
The limit is continuous. The empirical staircase itself is not an element
of $C(I)$, so convergence is stated in $\ell^\infty(I)$.

For the raw ELL tube **trimmed on $I$**, also require that the trim-grid
mesh tends to zero, $M_n/\log K_n\to\infty$, and the limiting depth cutoff
is a continuity and local strict-increase point. Then
$$
 P_R\{L_{\rm raw}(t)\le R(t)\le U_{\rm raw}(t)
              \text{ for every }t\in I\}\longrightarrow1-a. \tag{6.3}
$$
Here $K_n$ is the number of evaluated interior columns. Native-grid
spacing is sufficiently fine under the stated sample-size ratio.

*Proof outline.* There are four distinct steps.

1. **One-class weighted bridge.** Let
   $W_{ni}=nE_i/\sum_{r=1}^nE_r$, with iid Exp$(1)$ variables.
   These are exchangeable, nonnegative weights summing to $n$.
   Their moments of every fixed order are uniformly bounded, and
   $n^{-1}\sum(W_{ni}-1)^2\to1$ in probability.
   Thus conditions A1–A5 of Praestgaard–Wellner hold: the moment bound
   supplies the required $L_{2,1}$ and tail conditions. The class of
   half-line indicators is measurable and Donsker with bounded envelope.
   Their Theorem 2.1 gives the conditional weighted empirical bridge;
   Theorem 2.2 also supplies the weaker in-probability version sufficient
   here. [Praestgaard–Wellner (1993), pp. 2056–2057](https://sites.stat.washington.edu/jaw/JAW-papers/jaw-praest-93AP.pdf).
2. **Transfer to $n+1$ spacings.** Use the same exponentials and compare
   the partial sums normalized by $\sum_{1}^{n}E_i$ and by
   $\sum_{1}^{n+1}E_i$. Their maximum anchor discrepancy is at most
   $E_{n+1}/\sum_{1}^{n}E_i=O_p(n^{-1})$. Moving between step conventions
   costs at most a maximal spacing. For two-class ROC completion, use the
   regular-interior bound in §3.1. All these errors are
   $o_p(n^{-1/2})$, including conditionally in probability.
3. **Differentiate the ROC map.** In placement coordinates,
   $\Psi(A,B)=B\circ A^{-1}$ and the population pair is
   $(\operatorname{id},R)$. For continuous tangents,
   $$
    \dot\Psi(h_0,h_1)(t)=h_1(t)-R'(t)h_0(t).
   $$
   Expand the inverse and then $R$ uniformly on the enlarged interior
   interval. Independent class bridges give (6.1)–(6.2).
4. **Transfer the trim.** The Gaussian pointwise tail depth of a path $z$
   is $\Phi(-|z(t)|/\sigma(t))$, where
   $$
    \sigma^2(t)=R(t)(1-R(t))+\lambda R'(t)^2t(1-t).
   $$
   Hence the limiting ELL central set is exactly
   $\{\|z/\sigma\|_{\infty,I}\le c_a\}$, where
   $$
    P\{\|Z/\sigma\|_{\infty,I}\le c_a\}=1-a.
   $$
   Marginal empirical-CDF control (§11) and cutoff regularity transfer
   this set to the finite cloud. Finally $-Z\overset d=Z$, so the truth
   has the same limiting inclusion probability as a centered cloud draw.

A publication appendix should spell out the uniform conditional
quantile/depth convergence and completion comparison. This is a
construction-specific proof outline, not a fully formal appendix proof.

### 6.2 The scope matters for the shipped algorithm

Three distinctions matter when applying Theorem 7. Section 6.2a
shows how the two computational budgets affect full-grid coverage.

- **Interior coverage versus interior calibration.** Trimming over the
  whole curve and then inspecting $I$ does not give equality in (6.3).
  Other locations determine a different cutoff. Full-grid calibration
  can be more conservative on $I$, and moving tails are outside the
  theorem altogether.
- **Fixed simulation budget.** Production's default is $M=20{,}000$ at every
  size and level. This does not satisfy $M_n/\log K_n\to\infty$ along an
  unbounded sequence.
- **Thinned trim grid.** Above 2,001 columns, production keeps about
  1,000 interior trim points plus the first and last 50. Its interior
  mesh does not tend to zero. Building the tube on the full grid does
  not restore the omitted depth constraints.

The direction of the thinning effect is exact. The thinned rows are a subset
of the full grid, so Proposition 10b gives $j_{\rm thin}\ge j_{\rm full}$ on
every cloud, and the thinned band is nested inside the full-grid band
pointwise: thinning can only narrow the band and can only lose coverage. On
300 paired binormal AUC .8 replicates at $n_0=n_1=5{,}000$, the thinned depth
was 6–15% larger and the band .6–1.7% narrower; coverage was .667 against .680
at $\alpha=.5$, .883 against .887 at $.2$, and .963 on both at $.05$. At this
size the cost is within the surplus of §6.6.

Thus Theorem 7 concerns a well-defined asymptotic version, not full-curve
asymptotic validity for all production settings. These are specifications
to test or alter in a future implementation, not changes made here.

In the **interior-calibrated** regime, fixed $C>1$ has limiting coverage
$(1-\alpha)^C$, below nominal. An exponent remap is not asymptotically
free. This is not a theorem assigning that exact limit to the capped,
thinned, full-curve implementation.

### 6.2a When the trim cannot keep up with the output grid

A larger cloud resolves smaller tail probabilities. More trim columns
allow the selected tail probability to shrink. If either budget stays
bounded while the native grid grows, the minimum tail probability
needed for coverage can fall below the resolution of the trim.
The lower edge alone suffices to show this even on the diagonal.

**Finite bound.** Write $n=n_0,m=n_1$. Given the labels, at an interior
knot $t=k/n$ form the [path-tail score](path_tail.md#1-construction-and-exact-properties)
$$
 A_L(t,r)=P(J\ge p_I),\qquad
 I\sim\mathrm{Bin}(n,t),\quad J\sim\mathrm{Bin}(m,r)
$$
with independent fresh counts. In (3.2), $I$ counts the negative
anchors up to $t$ and $J$ the positive anchors up to $r$. Hence
$A_L$ is exactly the probability that one lower bracket endpoint
lies at or below $r$. Every completion lies above its lower endpoint.

Let $B\ge1$ bound the number of trim columns, $a\in(0,1)$ be the
effective trim fraction and $M\ge2$ the number of draws. At most
$2s$ draws at one column have inclusive two-sided rank at most $s$,
including with ties. At most $2Bs$ draws can therefore have minimum
depth at most $s$. By §5 the selected depth satisfies
$$
 j\ge d=\min\left\{\lfloor M/2\rfloor,
 \left\lceil\frac{\lfloor aM\rfloor+1}{2B}\right\rceil\right\}.
$$
Compare [Myllymäki et al., Eq. (32)](https://arxiv.org/pdf/1307.0239).
Complement trimming and its empty-set fallback preserve the bound.

Consider knots with $p_{k+1}>0$, where the lower allowance is inactive.
For the default tightened hybrid also require $k_L(d)<k<k_R$ in the
[mask of §§2.2–2.4](hybrid_band.md#22-left-prefix). Increasing the depth
can only move the left cut earlier, so these knots are exterior for
every cloud. Let $T$ be the smallest $A_L(t,R(t))$ among eligible
knots, or one if there are none. Then
$$
 P_*(\text{cover}\mid p)\le P\{\mathrm{Bin}(M,T)\ge d\}
 \le \min(1,MT/d).
$$
Indeed the labels and truth identify a minimizing knot before any
auxiliary draws. Coverage there requires at least $d$ lower bracket
endpoints at or below the truth, even if the same cloud selected $j$.
The count is binomial. The second inequality is Markov's. This gives
a way to screen a population for failure using only its rank paths.

**Consequence for smooth ROCs.** Let $n,m\to\infty$ with
$n/m\to\varrho\in(0,\infty)$ and fix $a$. Suppose $R$ is continuous,
strictly increasing from zero to one and continuously differentiable
on $(0,1)$. For both the fiducial rule and the default tightened hybrid,
strict simultaneous coverage on the native grid tends to **zero**
if either $M$ or $B$ stays bounded. This includes $R(t)=t$ and
$R(t)=\sqrt t$.

*Proof.* In either case $d/M\ge c>0$ uniformly. Use $d\ge1$ for
bounded $M$ and $d/M\ge\min(1/3,a/(2B))$ for bounded $B$.
Take any fixed finite list of interior locations and their nearest
native knots. The empirical positive fractions there converge to
positive numbers. For the hybrid the left cut stays bounded since
the binomial reach probability at depth $d$ is at most $e^{-k}/c$.
The largest positive placement tends to one, so $K/n\to0$ in
probability. The mean $(K+1)/(n+1)$ of the corresponding Beta law
tends to zero, hence so does its fixed upper quantile. Thus every
listed knot is eligible with probability tending to one.

By the [regular interior limit](path_tail.md#5-the-regular-interior-and-kinks-at-a-fixed-cutoff),
the lower scores on this list converge jointly to $\Phi(-Z(t))$
for a standardized Gaussian process $Z$. Interior equicontinuity
allows the nearest knots. The two-bridge covariance and Cauchy–Schwarz
bound each correlation by the larger of
$e^{-|\Delta\operatorname{logit}t|/2}$ and
$e^{-|\Delta\operatorname{logit}R(t)|/2}$. Both log odds tend to
$-\infty$ at the left end.

Given $u,\eta\in(0,1)$, choose $b$ with $(1-u)^b<\eta$. Choose
$b$ fixed locations towards zero, separated enough in both log odds
that the probability all limiting scores exceed $u$ is below $2\eta$.
This is possible because the covariance matrix approaches the identity
as the separations grow. Now let the sample sizes grow. The finite
bound gives limiting upper coverage at most $2\eta+u/c$. Send
$u,\eta$ to zero. Every Gaussian approximation used a fixed interior
list.

The proof also applies to a pointwise tube of full brackets at the
same depths. It gives no practical onset and assumes real arithmetic,
strict scoring and a growing output grid. The measurements in §6.2
and the [hybrid suite](hybrid_band.md#37-simulation-evidence) remain
the evidence for the sizes tested. Growing both budgets is necessary
in this regime. A sufficient growth rule is open.

**A sufficient cap for a different full-bracket rule.** Suppose a
deterministic raw path-tail cutoff $\ell$ has simultaneous error
at most $\alpha_0$ on a declared class. One example is
$2s\,g(\ell)\le\alpha_0$ for [at most $s$ jumps before one](path_tail.md#2-the-pointwise-law-and-staircases),
where $g(x)=x(1-\log x)$. For $K_g$ fixed output knots choose an integer
$1\le d_0\le M/2$ satisfying
$$
 2K_g P\{\mathrm{Bin}(M,\ell)<d_0\}\le\eta.
$$
Take pointwise full-bracket order statistics at depth $\min(j,d_0)$,
returning the full band if no cap exists. On the raw coverage event
each required success count is conditionally binomial with success
probability at least $\ell$. A union bound over edges and knots gives
total error at most $\alpha_0+\eta$ for the outward steps. The cap
allows $j$ to depend on the same draws. Direct evaluation of the raw
tube avoids this extra simulation error. A searched cutoff alone
does not supply the required class guarantee.

### 6.3 Which side should fail?

**Proposition 7a (sharp near-balance in the Gaussian limit).
[Exact for the limiting Gaussian band; asymptotic for Theorem 7]**

For $s,t\in I$ the covariance is
$$
 \begin{aligned}
 K(s,t)
 &=R(\min(s,t))-R(s)R(t)\\
 &\quad+\lambda R'(s)R'(t)\{\min(s,t)-st\}\ge0.
 \end{aligned}                                           \tag{6.4}
$$
Let $X(t)=Z(t)/\sigma(t)$ and choose $c$ with
$P(\sup_I|X|>c)=a$. Define
$$
 p=P(\sup_I X>c)=P(\inf_I X<-c),\qquad
 b=P(\sup_I X>c,\ \inf_I X<-c).
$$
Then
$$
 \boxed{\quad
 \frac a2\le p\le1-\sqrt{1-a},\qquad
 0\le b\le(1-\sqrt{1-a})^2.
 \quad}                                                   \tag{6.5}
$$

*Proof.* Gaussian sign symmetry gives equal directional probabilities,
and inclusion–exclusion gives $a=2p-b$. Nonnegative Gaussian covariances
imply association: increasing events are positively correlated.
The upper excursion is increasing and the lower excursion is decreasing,
so $b\le p^2$. Therefore $a\ge2p-p^2$; combine this with $b\ge0$.
Apply the finite-dimensional result on increasing finite grids and pass
to the continuous-path limit. The association result is
[Pitt's theorem (1982), author-provided paper](https://www.researchgate.net/publication/38361783_Positively_Correlated_Normal_Variables_Are_Associated).
$\square$

At $a=.05$, each directional whole-interval probability is between
.025000 and .025321, and both-sided failure is less than .000642.
At $a=.5$, the corresponding upper limit is approximately .29289322.
This is substantially stronger than the generic range $[a/2,a]$.

For the data-centered band, truth below the lower edge corresponds to a
positive empirical excursion; truth above the upper edge corresponds to
a negative one. Large systematic lower-edge imbalance cannot be explained
by the symmetric first-order interior law alone. It directs attention to
tails, completion, finite-sample bias, or asymmetric postprocessing.
It does not identify which one without experiments.

### 6.4 Equal local levels are not equal regional errors

In the same limit, the pointwise one-sided failure probability is
$\Phi(-c)$ at every nondegenerate interior FPR. This is a genuine reason
to like studentization.

But $P(\sup_{t\in A}X(t)>c)$ also depends on correlations within $A$.
Equal-length FPR intervals can contain different numbers of effectively
distinct excursions. Equal local levels therefore do not equalize
regional failure rates, first-crossing locations, or the location of
maximum violation. Exact endpoints cannot have the same error rate as
nondegenerate interior points.

A regional-level design can assign thresholds $c(t)$, calibrated against
the *joint* process, to redistribute errors. For the Gaussian surrogate,
the explicit area optimization is
$$
 \min_{c(t)\ge0}\int_I \sigma(t)c(t)\,dt
 \quad\text{subject to}\quad
 P\{|Z(t)|\le\sigma(t)c(t)\ \forall t\in I\}\ge1-\alpha.
 \tag{6.6}
$$
Regional balance constraints make the efficiency tradeoff explicit.
Estimating this design from the same sample requires a further
asymptotic argument; it is not an exact distribution-free band.

### 6.5 What an unconditional fiducial draw looks like

Conditional convergence in (6.1) to a nonrandom law gives
$$
 \left(\sqrt{n_1}(\widehat R-R),
       \sqrt{n_1}(\widetilde R-\widehat R)\right)
       \Rightarrow (Z,Z'),
$$
where $Z'$ is an independent copy of $Z$. Consequently
$$
 \sqrt{n_1}(\widetilde R-R)\Rightarrow Z+Z',
$$
whose covariance is $2K$.

The conditional cloud must reproduce estimation uncertainty *around its
random data center*. An unconditional draw includes both center error
and auxiliary error. Dividing the conditional spread by $\sqrt2$ would
destroy the calibration argument.

### 6.6 A second-order smoothing heuristic for interior over-coverage

Theorem 7 is a first-order statement. The raw tube nevertheless over-covers on
benign shapes at every tested size, most visibly at large $\alpha$, and the
surplus is still there on interior-only versions. The proposed explanation
is a second-order smoothing effect. It suggests the same rate at regular
interior points, with a coefficient depending on location and ROC shape;
neither that rate nor a universal sign of the effect is proved here.

**Representation. [Asymptotic; heuristic derivation, checked numerically]**
Let $N_b(t)$ count the negative anchors of draw $b$ at or below $t$, and put
$\beta_b(t)=N_b(t)/n_0-t$. Conditional on the data, the anchors are uniform
order statistics, so $N_b(t)\sim\operatorname{Binomial}(n_0,t)$ exactly and
$$
 h_t^2=\operatorname{Var}_*\beta_b(t)=\frac{t(1-t)}{n_0}.
$$
On a fixed interior, approximate $\beta_b(t)$ by $N(0,h_t^2)$.
At FPR $t$ the draw reads the rank path at empirical FPR $t+\beta_b(t)$, then
maps the positive count there through its own positive anchors, whose bridge
is $\gamma_b$. With $E=\widehat R-R$ the sampling error, a schematic
representation is
$$
 \begin{aligned}
 \widetilde R_b(t)-R(t)&\approx Z'_b(t)+E\big(t+\beta_b(t)\big)+q_b(t),\\
 Z'_b(t)&=R'(t)\beta_b(t)+\gamma_b(R(t)),\\
 q_b(t)&=R(t+\beta_b(t))-R(t)-R'(t)\beta_b(t).
 \end{aligned}                                           \tag{6.7}
$$
The auxiliary bridge term $Z'_b$ has the sampling covariance to first order,
consistent with Theorem 7. Equation (6.7) is not an expansion with a proved
second-order remainder: finite-sample and completion errors, replacement of
the positive bridge's random argument by $R(t)$, and Gaussian approximation
errors still need control. The data enter through $E$ at a randomly shifted
argument. Averaging this representation motivates the cloud-centre approximation
for $m=E_*\widetilde R_b$,
$$
 m(t)-R(t)\approx(\mathsf K_tE)(t)+b_R(t),\qquad
 b_R(t)=(\mathsf K_tR)(t)-R(t),\qquad
 (\mathsf K_tf)(t)=E_{Z\sim N(0,1)}f(t+h_tZ).              \tag{6.8}
$$
This operator is local: on a fixed interior a bounded extension outside a
neighborhood contributes exponentially little. Its bandwidth is
$h_t\asymp n_0^{-1/2}$, about $\sqrt{n_0t(1-t)}$ grid cells. The smoothing
bias $b_R$ cannot be silently dropped. If $R$ has a bounded second derivative
on the neighborhood, $b_R(t)=O(h_t^2)=O(n_0^{-1})$ uniformly there. At a
bounded positive class-size ratio this is smaller than the proposed
$n^{-3/4}$ unstandardized roughness scale. The $C^1$ assumptions of Theorem 7
alone do not establish that comparison or control the other remainders.

Keeping the bias and curvature terms, the schematic centered expressions are
$$
 \begin{aligned}
 R-m&\approx-\mathsf K_tE-b_R,\\
 \widetilde R_b-m&\approx Z'_b+\{E(t+\beta_b)-\mathsf K_tE\}
                              +\{q_b-b_R\}.
 \end{aligned}                                           \tag{6.9}
$$
When the omitted terms and smoothing bias are negligible at the scale of
interest, the truth's deviation is approximately a smoothed error process.
A draw's deviation additionally contains auxiliary bridge and resampling
fluctuations. This is the mechanism explored below.

**Heuristic consequences.** Let $\omega(t)=R'(t)\{1+\lambda R'(t)\}$, the local variogram
rate of $Z$ in (6.2): $\operatorname{Var}\{Z(t+s)-Z(t)\}\approx\omega(t)|s|$.

1. *Scale.* From (6.9) and $E|\beta-\beta'|=2h_t/\sqrt\pi$,
   $$
    \frac{\operatorname{Var}(R-m)}{E\operatorname{Var}_*(\widetilde R_b)}
    \approx\frac{1-\kappa(t)}{1+\kappa(t)},\qquad
    \kappa(t)=\frac{\omega(t)h_t}{\sqrt\pi\,\sigma^2(t)}.    \tag{6.10}
   $$
   On the balanced diagonal $\kappa=\{\pi n t(1-t)\}^{-1/2}$: .05 at
   $n=500$, $t=.5$. This is an $n^{-1/2}$ effect.
2. *Roughness.* The tube's depth is calibrated on paths that are rough down to
   the grid. The truth's deviation is smooth below $h_t$, so its supremum
   lacks fine-scale excursions. This suggests a cutoff surplus of order
   $\sqrt{\omega(t)h_t}/\sigma(t)\asymp n^{-1/4}$ in normal-score units,
   potentially larger than the scale effect. The coefficient varies with
   $t$ and $R$; deriving a supremum-quantile rate from this local calculation
   and controlling the other terms remain open.
3. *Implicit slope.* The cross term between $R'\beta_b$ and $E(t+\beta_b)$
   makes the cloud's spread use the slope of $\widehat R$ at bandwidth $h_t$.
   A fluctuation scale of $n^{-1/4}$ is suggested by this bandwidth. A
   second-order expansion is needed to separate its random and bias terms.

Items 1 and 2 suggest conservative effects after neglecting the other terms.
Neither proves a coverage rate or sign, and neither addresses corners,
jumps, or unseen mass.

**Checks.** Scripts in `experiments/fable_checks_20261110/` (`pit.py`,
`smooth.py`, `smooth2.py`, `thin.py`), on binormal AUC .8 and the diagonal at
500/500, 300–400 replicates:

- The squared increment of the truth's standardized deviation from the centre
  is 33–50 times smaller than a draw's at lag one grid cell, 12–15 times at lag
  4, and 3.3–3.9 times at lag 16; $h_t$ is 11 cells at $t=.5$.
- The raw tube, trimmed and checked on FPR $(.1,.9)$ only, misses at
  .020–.022, .090–.110, and .273–.285 for $\alpha=.05,.2,.5$. The locations of
  the truth's deepest excursion have the same distribution over FPR deciles as
  the draws' own in these checks. The observed surplus is spread across the
  interior, consistent with the smoothing mechanism rather than solely an
  end-geometry effect.
- The standardized second moment of $R-m$ averages about .93 over the probe
  points (range .84–1.07 across points and three shapes, each with standard
  error near .08), consistent with (6.10) but not resolved by it at this
  replication.
- At $n_0=n_1=5{,}000$ the production band still covers .667, .883, .963.
  The $\alpha=.5$ surplus has fallen from about .23 to .17 for a tenfold
  increase in $n$, consistent with slow decay but not enough to identify its rate.

**A trim calibrated for a smooth truth. [Heuristic; prototype measured]**
Equation (6.9) motivates approximating the truth's deviation by a smoothed
draw when the bias and remainders are small. Form pseudo-truths
$P_b=m+s\cdot\mathsf K\{(c_b-m)/s\}$, with $s$ the
column standard deviation of the cloud, compute their depths *against the
unsmoothed cloud*, and take the trim depth as the $(\lfloor aM\rfloor+1)$-th
smallest of those depths. The tube is still an order-statistic tube of the
original cloud; only the depth changes, and it is larger.

On interior columns (at least 8 ranks from each end on both axes), 250
replicates per cell, $M=6{,}000$:

| Shape, sizes | $\alpha$ | Interior miss, production trim | Interior miss, smooth-truth trim | Width ratio |
|---|---:|---:|---:|---:|
| Binormal .8, 500/500 | .5 | .304 | .524 | .83 |
| | .2 | .104 | .208 | .87 |
| | .05 | .032 | .060 | .91 |
| Heteroskedastic (σ ratio 3), 500/500 | .5 | .300 | .440 | .85 |
| | .2 | .116 | .172 | .89 |
| | .05 | .040 | .056 | .92 |
| Binormal .95, 150/150 | .5 | .320 | .544 | .76 |
| | .2 | .112 | .208 | .81 |
| | .05 | .020 | .048 | .86 |

The corrected interior miss rates are at nominal within sampling error (about
.03 at $\alpha=.5$, .015 at .05) on all three shapes and levels, at 8–24%
less width. These results support the smoothing hypothesis on the tested
cells, but do not isolate it from other second-order terms or prove the
proposed cutoff rate.

This is not a free improvement of the shipped band. Interior conservatism may
absorb part of the exterior risk of the hybrid (§10.4): the
recalibrated hybrid already returns healthy cells to the raw band's coverage,
and its lowest cells sit at .948–.960. If a smooth-truth depth brought interior
coverage to nominal, remaining exterior failures could cause under-coverage.
Their joint behavior must be assessed. The kernel is also wrong at the ends, where the cloud
is skewed and $h_t$ is comparable to $t$: applied to all columns without
standardization it produced a *smaller* depth at $\alpha=.05$. It belongs on
the complement of the floor region, as a candidate arm with its own study, not
as a change to the default.

**Implications and open questions.** The interior calibration theorem already
shows why a fixed $C>1$ cannot preserve the nominal limit in its regime.
Smoothing offers a candidate correction that changes with sample size,
but its second-order validity and its interaction with the hybrid's exterior
risk require further proof and experiments.

## 7. Why the tails are a different experiment

### 7.1 Interior Gaussian scale versus endpoint spacing scale

At fixed interior FPR, fluctuations are root-$n$ Gaussian. For fixed $k$,
the negative order statistic satisfies
$n_0U_{(k)}\Rightarrow\operatorname{Gamma}(k,1)$.
Endpoint positive spacings have the exponential scale $1/n_1$.
Replacing these by their means erases order-one *relative* uncertainty.

The maximum-gap result does not repair this automatically. A gap of
absolute mass $O(1/n)$ can be the entire mass of a tail feature. For a
sliver whose expected observed count stays bounded, the chance of seeing
none remains bounded away from zero.

### 7.2 What the completed experiments establish

The boundary follow-up ([research record](research_record.md) Q2) found a curved,
nonmonotone failure wedge for shifted heavy-tailed families. The
Stage F study (research record Q3) subsequently tested 160 cells
with 42,000 paired replicates. At $\alpha=.05$:

| Design | Cells | Raw $C=1$ coverage, cell macro | Frontier hybrid |
|---|---:|---:|---:|
| A: enriched replay and stress | 116 | .9256 | .9843 |
| B: prospective adversarial transfer | 30 | .8294 | .9823 |
| C: seven shapes at two sizes | 14 | .9679 | .9804 |

These are design-specific averages, not coverage averaged over a natural
population of ROC curves. The measured hybrid minimum was .940 in A.
The report's interval check did not find a significantly undercovered
cell; that does not rule out deficits at its replication counts.

Fresh sliver cells gave raw coverage .505–.613 and hybrid coverage
.978–.988. In five cells, raw conditional coverage was zero observed
when the sliver went unobserved. Lower-edge failing replicates fell
from 1,413 to 130 in A and from 1,990 to 98 in B; hybrid upper-edge
counts were 234 and 137. The floor repairs the dominant directional
defect but leaves a residual tilt toward upper-edge misses.

Residual hybrid violations were mostly in the unprotected interior;
halving the M3 error level barely changed coverage. A wider boundary
margin is not automatically the best next expenditure of width.
See the report for region localization and paired evidence.

### 7.3 Calibration constants are diagnostics, not laws

A fit of coverage versus $C$, sample size, or AUC is a calibration model.
It can fail when trim depth is discrete, when depth saturates, when a new
tail feature becomes visible, or when a sliver remains unseen.

There is no proved monotonicity of coverage in sample size, AUC, or
tail index for this band. Apparent erosion laws, global powers
$(1-\alpha)^\gamma$, and universal numerical wedges should not be
promoted to distribution-free statements.

### 7.4 Convex hooks: exact geometry, approximate risk

Let $\tau(s)=1-R(1-s)$ and $\rho(s)=\tau(s)/s$. When densities exist,
$R'(t)=g(x)/f(x)$ at $x=Q_F(1-t)$.
Concavity of $R$ on a right-tail interval implies convexity of $\tau$
there and nondecreasing $\rho$ when the interval starts at zero
with $\tau(0)=0$. Convexity of $R$ gives the reverse.

The converse from monotonicity of $\rho$ to curvature is false:
a monotone secant-slope ratio is a star-shapedness condition, weaker than
convexity. A tail likelihood ratio tending to a positive constant
does not determine which direction it approaches that constant.

**Exact shifted-Student-$t$ geometry.** For negatives $T_\nu$ and positives
$T_\nu+\delta$, $\delta>0$, differentiation of the log likelihood ratio gives
turning thresholds
$$
 x_\pm=\frac{\delta\pm\sqrt{\delta^2+4\nu}}2.
$$
The ROC is convex for thresholds $x>x_+$ and $x<x_-$, and concave between.
Its hook intervals are therefore
$$
 [0,t_L],\quad[t_R,1],\qquad
 t_L=P(T_\nu>x_+),\quad t_R=P(T_\nu>x_-).                   \tag{7.1}
$$
Since $x_-<0$ and $x_-\to0$ as $\delta\to\infty$,
$t_R>1/2$ and $t_R\to1/2$. Within this family, $[1/2,1]$ is the smallest
fixed right-terminal interval containing every right hook as the
positive shift varies. This is geometric optimality, not optimality
of a confidence-band floor.

**Endpoint mechanism model. [Heuristic, not an inequality]**
Uniform completion spreads an end spacing over a run that may contain
no evidence about the true within-run shape. At the left, with a fixed
local level $\ell$ and $Q=\log(1/\ell)$, a large-positive-run approximation
gives
$$
 L(1/n_0)\approx\frac{p_1}{n_1Q},\qquad
 r_L\approx
 \exp\{-n_0R^{-1}(Q R(1/n_0))\},                           \tag{7.2}
$$
where $p_1$ counts positives above the largest negative. Use the formula
only when $QR(1/n_0)<1$ and the count approximation is adequate.
For a linear corner it gives $\ell$; convexity can inflate this
lower-edge risk.

At the right, let $K$ count negatives below the smallest positive.
For $K>0$ and $1\le k\le K$, a Poissonized finite-grid approximation
for the deficit $k$ negative ranks from FPR one is
$$
 n_1(1-\widetilde R(1-k/n_0))
       \ \dot\sim\ E\,\frac{k}{K} Z_k,\qquad
 E\sim\operatorname{Exp}(1),\quad
 Z_k\sim\operatorname{Gamma}(k,\text{rate }k),               \tag{7.3}
$$
with independent factors in this approximation. If
$P(EZ_k>q_{k,\ell})=\ell$, then
$$
 P(EZ_k>q)=
 \frac{2(kq)^{k/2}}{\Gamma(k)}
 \mathcal K_k(2\sqrt{kq}),                                 \tag{7.4}
$$
where $\mathcal K_k$ is the modified Bessel function. This identity is
exact for the *product model*: integrate $e^{-q/z}$ against the Gamma
density. It does not make (7.3) exact for the production cloud.
As $k\to\infty$, $Z_k\to1$ and $q_{k,\ell}\to Q$; no monotonicity is needed.

Comparing (7.3) with the true deficit suggests the risk condition
$$
 \frac{n_1\tau(k/n_0)K}{k}>q_{k,\ell}.
$$
This preserves more endpoint randomness than replacing every gap by its
mean and helps explain the observed failure wedge.

The limitations are material: $K$ is data-dependent, selected $\ell$
is correlated with the data, small counts and axis interpolation matter,
and the two corner failures are not independent. Neither (7.2) nor
$1-(1-r_L)(1-r_R)$ is a proved miss probability. These belong in
diagnostic scores with prospective validation, not in a claimed error budget.

## 8. Coverage inequalities we can actually use

**Lemma 8 (widening and direction). [Exact]** If
$L_2\le L_1$ and $U_2\ge U_1$ pointwise, including after any data-dependent
selection, then
$$
 V^\pm(B_2;A)\subseteq V^\pm(B_1;A)
$$
for every region $A$. In particular $q_R(B_2)\le q_R(B_1)$.

If only the lower edge is lowered, upper-edge failures are unchanged.
Writing $V^-_i=V^-(B_i)$ and $V^+=V^+(B_1)=V^+(B_2)$, the exact gain is
$$
 q_R(B_1)-q_R(B_2)
   =P_R\{V^-_1\setminus(V^-_2\cup V^+)\}.                  \tag{8.1}
$$
Repairing a lower miss on a replicate that still misses above does not
improve simultaneous coverage. A one-sided floor can overshoot directional
balance even while improving coverage.

**Hybrid inequality. [Exact]** Let $B_F$ be any fiducial band and $B_M$
a full-curve honest band at error $\alpha_M$. Choose an arbitrary
data-dependent region $A$, take their pointwise hull on $A$, leave $B_F$
outside, and apply widening-only closure. Call the result $B_H$. Then
$$
 \boxed{\quad
 q_R(B_H)\le
 \min\left\{q_R(B_F),\
       \alpha_M+P_R(V(B_F;A^c))\right\}.
 \quad}                                                   \tag{8.2}
$$
No independence between $A$, either band, and the data is needed.
On the event that $B_M$ covers globally, the hybrid cannot miss in $A$.
A miss outside $A$ implies a fiducial exterior miss. This proves (8.2).

Directionally, replace $\alpha_M$ by
$P_R(V^\pm(B_M))$ and the exterior event by $V^\pm(B_F;A^c)$.
A global guarantee alone bounds each of these probabilities only by
$\alpha_M$. For M3 built from ELL class bands, Proposition 12i gives the
sharper
$$
 P_R(V^\pm(B_M))\le1-\sqrt{1-\alpha_M}
$$
for every $R$, which is $\alpha_M/2$ to first order (.0253 at
$\alpha_M=.05$). The in-region directional miss probability of the hybrid is
therefore capped at essentially half the M3 level, in each direction
separately. These regional claims concern the unclosed hull and widening;
the tightened closure needs the distinction in §10.7.

This is why rank-only, AUC-based, or cloud-based selection of a **floor
region** is allowed in (8.2). It is also why the regional M3 cap is not a
whole-band guarantee: the exterior term is still unknown.

**Closure, intersection, and selection. [Exact]**

- Stage F uses lower reverse cumulative minima and upper forward
  cumulative maxima. This widens the hull and preserves all preceding
  containments. It can propagate area cost outside the chosen region.
- The usual shape tightening—lower forward cumulative maxima and upper
  reverse cumulative minima—does not widen a band, but still preserves
  any event of global coverage of a monotone truth. If tightening yields
  an empty interval, the original band could not have covered a
  monotone truth globally.
- The full pointwise hull of two bands has error at most the smaller
  marginal error. Their intersection has error at most the sum of their
  marginal errors. Neither statement requires independence.
- If several bands are all valid on the **same common pivot event** of
  probability at least $1-\alpha$, their intersection or any selected
  one remains valid on that event. Separate marginal guarantees of
  $1-\alpha$ are not the same thing.

**Proposition 8a (quantitative coverage transfer).
[Exact implication; approximation terms require separate bounds]**

Let $T_n=\|\sqrt{n_1}(\widehat R-R)/\sigma\|_{\infty,I}$ and
$T=\|Z/\sigma\|_{\infty,I}$. Suppose
$$
 \sup_x|P(T_n\le x)-P(T\le x)|\le\kappa
$$
and, except on an event of probability $\delta$, the scaled lower and
upper band displacements from $\widehat R$ are uniformly within $r$
of $-c$ and $c$, respectively, after division by $\sigma(t)$.
Equivalently, both
$\|\sqrt{n_1}(L-\widehat R)/\sigma+c\|_{\infty,I}$ and
$\|\sqrt{n_1}(U-\widehat R)/\sigma-c\|_{\infty,I}$ are at most $r$.
Then, with $F_T$ the CDF of $T$,
$$
 F_T(c-r)-\kappa-\delta
 \le P\{R\in B\text{ on }I\}
 \le F_T(c+r)+\kappa+\delta.                               \tag{8.3}
$$
*Proof.* On the good approximation event,
$\{T_n\le c-r\}\subseteq\{R\in B\}\subseteq\{T_n\le c+r\}$.
Apply the two stated bounds. $\square$

This separates sampling approximation ($\kappa$), band/Monte Carlo
approximation ($r,\delta$), and Gaussian anti-concentration
$F_T(c+r)-F_T(c-r)$. We do not yet have useful uniform finite-sample
constants for these terms over arbitrary ROC shapes.

## 9. Missing-mass lower bounds: what cannot be made narrow

These arguments use continuous score laws and require no asymptotics.
They address unseen features directly rather than inferring impossibility
from a finite cloud.

**Lemma 9 (unseen positive mass). [Exact; derived here]** Let the baseline
$P_0$ have negatives uniform on $[0,1]$ and positives uniform on $[2,3]$.
Its ROC is $R_0(t)=1$ everywhere. In the alternative, positives have law
$$
 (1-\pi)\operatorname{Unif}[2,3]
       +\pi\operatorname{Unif}[-2,-1],
$$
so $R_\pi(t)=1-\pi$ for $0\le t<1$, and $R_\pi(1)=1$.

With probability $w=(1-\pi)^{n_1}$ no rare positive is observed.
Conditional on that event, the entire observed data law, including
independent algorithm randomization, is exactly the baseline law.
Every band honest at the alternative must therefore satisfy
$$
 w\,P_0\{\exists t<1:L(t)>1-\pi\}\le\alpha.                 \tag{9.1}
$$
If it is also honest at the baseline,
$$
 P_0\{W(B)\ge\pi\}\ge
       [\,1-\alpha-\alpha/w\,]_+.                         \tag{9.2}
$$
*Proof.* Under the alternative, the event in (9.1) is a lower-edge failure.
On the baseline event that $U(t)\ge1$ everywhere and
$L(t)\le1-\pi$ for every $t<1$, the area is at least $\pi$.
A union bound gives (9.2). $\square$

This is a probability statement for arbitrary, possibly randomized
procedures. It does not say every realized honest band must have a
particular pointwise edge.

**Corollary 9a (deterministic rank-only bands). [Exact]**
On the perfectly separated rank path, a deterministic rank-only band,
with edges in $[0,1]$ and honest over all continuous score distributions,
must satisfy
$$
 U(t)=1,\qquad L(t)\le\alpha^{1/n_1}\quad(0\le t<1).        \tag{9.3}
$$
The upper assertion follows from baseline validity: this path occurs
with probability one. For the lower edge, if
$(1-\pi)^{n_1}>\alpha$, failing anywhere on that path would already
violate alternative coverage. Let $\pi\uparrow1-\alpha^{1/n_1}$.

**Corollary 9b (unseen high-scoring negatives). [Exact]** For the same
separated rank path, put a fraction $\epsilon$ of negative mass above
the positive support. Its ROC is zero for $0\le t<\epsilon$, while
the chance of seeing no such negative is $(1-\epsilon)^{n_0}$.
Consequently the same deterministic honest band must satisfy
$$
 L(t)=0\quad\text{for }0\le t<1-\alpha^{1/n_0}.             \tag{9.4}
$$
For a randomized procedure the corresponding statement is
$(1-\epsilon)^{n_0}P_0\{\exists t<\epsilon:L(t)>0\}\le\alpha$.

Combining (9.3) and (9.4) gives an area lower bound on the separated path:
$$
 \boxed{\quad
 W(B)\ge1-\alpha^{\,1/n_0+1/n_1}
 \sim\log(1/\alpha)(1/n_0+1/n_1).
 \quad}                                                   \tag{9.5}
$$
The [sharp joint bound](frey_band.md) replaces the constant plateau in this argument by a curved frontier and proves attainability on this path.

The deterministic rank-only qualification is essential; (9.1)–(9.2)
are the appropriate version when Monte Carlo randomization remains.

These explain an unavoidable $1/n$ tail-width cost even for apparently
perfect separation. They do not prove M3 is optimal, or that every
dataset requires zero lower edge over a universal seven-rank strip.
The constants follow from a specified indistinguishability argument
and error level.

**Proposition 9c (missing-mass counterexamples and worst-case coverage bounds).
[Exact inequalities for the mathematical construction]** Fix $n_0\ge2$,
$n_1\ge1$, $\alpha\in(0,1)$, $M\ge100$ and $C>0$, and let $B_F$ be the
band of §5 with its allowances, evaluated in exact arithmetic. On the
separated path $\widehat k_k=n_1$ for every $k$, so the lower allowance never
applies and $U\equiv1$.

*(a) Left corner.* Every polyline rises from $(0,0)$ through points with
strictly positive coordinates, so $c_b(t_1)>0$ for every draw and
$L(t_1)=c_{(j)}(t_1)>0$ almost surely. Under Corollary 9b's alternative with
any $\epsilon\in(1/n_0,1)$, $R(t_1)=0$ and the separated path has probability
$(1-\epsilon)^{n_0}$. Hence
$$
 \inf_{F,G}P\{R\in B_F\}\le1-\Big(1-\frac1{n_0}\Big)^{n_0}
 \ \downarrow\ 1-e^{-1},                                    \tag{9.6}
$$
at most .652 for $n_0\ge10$. This is an infimum bound obtained as
$\epsilon\downarrow1/n_0$, not necessarily the coverage of one fixed
construction. It rules out uniform nominal coverage whenever
$\alpha<(1-1/n_0)^{n_0}$, independently of $M$ and $C$; it does not prove
failure at every level for each fixed sample size. Mass below $1/n_0$ cannot
be used here, because $L(0)=0$ and the left-extension of §1 already give
$L=0$ on $[0,t_1)$.

*(b) Right corner.* Put $\Delta=1-L(t_{n_0-1})$ on the separated path. Its law
depends only on $(n_0,n_1,\alpha,M,C)$, through the cloud. Under Lemma 9's
alternative, $R_\pi(t_{n_0-1})=1-\pi$, so for every $\pi\in(0,1)$
$$
 P_{R_\pi}\{R_\pi\in B_F\}\le1-(1-\pi)^{n_1}\,P_*\{\Delta<\pi\}.   \tag{9.7}
$$
**Right-corner scaling. [Heuristic and empirical]** On the separated path the
negatives share the last positive gap, and a draw
whose last negative anchor lies left of $t_{n_0-1}$ has
$1-c_b(t_{n_0-1})=S^1_{\rm last}(1-f_{(n_0)})/\{n_0(1-u_{n_0})\}$: an
end spacing times a within-gap interpolation factor. This is (7.3) with
$K=n_0$, $k=1$. The last-segment condition has probability
$(1-1/n_0)^{n_0}\to e^{-1}$, so this formula alone does not control all
draws or the selected lower edge. It motivates a $1/(n_0n_1)$ scale, which
is supported over the measured range: at $\alpha=.05$, $M=20{,}000$,
$n_0n_1\Delta$ is 12.5–14.1 at 100 per class and 12.6–13.6 at 1,000 per
class (20 clouds each).

For fixed $c$ and $\pi=c/(n_0n_1)$, (9.7) becomes
$$
 P_{R_\pi}\{R_\pi\in B_F\}
 \le1-\left(1-\frac{c}{n_0n_1}\right)^{n_1}
          P_*\{n_0n_1\Delta<c\}.                            \tag{9.8}
$$
The first factor in the product is approximately $e^{-c/n_0}$, but a zero
limit for the bound also requires $P_*\{n_0n_1\Delta<c\}\to1$. A measured
range from finitely many clouds does not establish that convergence for
fixed $c$. These calculations therefore do not prove a zero-coverage limit.

**Corollary 9c.1 (all interpolation segments).** On the separated path,
write $n=n_0,m=n_1$. For $0<x<n$,
$$
 P_*(nm\Delta>x^2)\le M(e^{-x}+e^{1-x/2}).
$$
For one draw let $H$ count negative anchors to the right of $1-1/n$.
It is binomial with mean one. When $H<n$, the negative anchor immediately
to the left has height $1-S(1-f_{(n-H)})$, where $S$ is the terminal
positive spacing and the $f$'s are sorted independent uniform fractions
in it. Monotonicity bounds the deficit by $S(1-f_{(n-H)})$.
Now $P(mS>x)\le e^{-x}$. The fraction factor exceeds $x/n$
only if $Z\le H$, where $Z$ counts fractions above $1-x/n$ and is
independent of $H$, binomial with mean $x$. This event includes $H=n$,
where there is no left negative anchor. Markov applied to $2^{H-Z}$ gives
$P(Z\le H)\le(1+1/n)^n(1-x/(2n))^n\le e^{1-x/2}$.
Union over draws suffices for every adaptive depth.

Take $x=2\log(eMn)$ with $\log M=o(\sqrt n)$ and
$\pi=2x^2/(nm)$. By (9.7) coverage is at most
$2x^2/n+M(e^{-x}+e^{1-x/2})=o(1)$ uniformly in $m\ge1$.
This also proves tightness of $nm\Delta$ for fixed $M$ as $n$ grows.
The result uses strict coverage and a growing scaled sliver.

*Checks* (300 replicates at 100 per class, 150 at 1,000; M3 covered every
replicate in every cell):

| Construction | $n_0=n_1$ | Parameter | $P$(feature unseen) | Raw tube coverage |
|---|---:|---|---:|---:|
| Right, (9.7) | 100 | $\pi=40/n_0n_1$ | .670 | .360 |
| | 100 | $\pi=100/n_0n_1$ | .366 | .663 |
| | 1,000 | $\pi=40/n_0n_1$ | .961 | .040 |
| | 1,000 | $\pi=100/n_0n_1$ | .905 | .080 |
| Left, (9.6) | 20 / 100 / 1,000 | $\epsilon=1.05/n_0$ | .34–.35 | .17 / .22 / .25 |

In the right-corner cells the tube covered exactly when a rare positive was
observed. In the left-corner cells it also missed in most replicates that did
contain a high-scoring negative, because the truth jumps from 0 to 1 within
the first few grid points.

Two readings matter. First, (9.6)–(9.8) concern the strict simultaneous
criterion. In the measured right-corner case at 1,000 per class the sliver
mass is $\pi=4\times10^{-5}$; the actual lower-edge exceedance at
$t_{n_0-1}$ on the separated path is $(\pi-\Delta)_+$. The left-corner
miss is not small: $L(t_1)$ is .17–.21 where the truth is zero. Second, the
separated path is the limiting case of the ordinary mechanism of §7.4. With a
saturated run of $K$ negatives the same argument gives a miss whenever a
positive sliver of mass above about $q_{1,\ell}/(n_1K)$ lies below that run,
and such a sliver is unseen with probability $(1-\pi)^{n_1}$; this is the
sliver family measured at .505–.613 (§7.2).

**A tolerance form of honesty. [Definition; proposal]** The corner failures
differ by orders of magnitude in the size of the miss, which the binary
criterion hides. Call a band $(\alpha,\tau)$-honest if
$P_R\{\exists t:R(t)<L(t)-\tau\ \text{or}\ R(t)>U(t)+\tau\}\le\alpha$
throughout the class. Every exact statement here is the case $\tau=0$.
For the particular right-corner alternative with $\pi=c/(n_0n_1)$,
$\tau\ge\pi$ suppresses its lower-edge failure on the separated path.
Part (a) still gives a failure when $\tau<L(t_1)$, and other slivers can
have larger effects. A tolerance of order $1/n_1$, the empirical TPR step,
is a possible scale to study for an exterior bound in (10.11). It changes
the inferential target; no uniform bound or removal of the general
unseen-mass obstruction follows from this proposal.

**Proposition 9d (continuum M3 on the separated path). [Exact]** Let
$\gamma_0,\gamma_1$ be the calibrated ELL class levels of §12.1. On the
separated path the continuum composition before grid sampling is
$$
 U\equiv1,\qquad
 L(t)=\begin{cases}0,&t\le1-\gamma_0^{1/n_0},\\
 \gamma_1^{1/n_1},&1-\gamma_0^{1/n_0}<t<1,\end{cases}\qquad
 W(B_{\rm M3})=1-\gamma_0^{1/n_0}\gamma_1^{1/n_1}.          \tag{9.9}
$$
*Proof.* In the explicit form (12.1d), $p_i=n_1$ for every $i\ge1$, so the
upper edge is the sentinel. $i_L(t)=0$ iff
$t\le b^+_{0,1}=1-\gamma_0^{1/n_0}$, the Beta$(1,n_0)$ quantile, and otherwise
$L=b^-_{1,n_1}=\gamma_1^{1/n_1}$, the Beta$(n_1,1)$ quantile. $\square$

The area in (9.9) integrates the continuum composition. Sampling it and
using the conservative step extension gives $W_{\rm step}$ of §1, which
can be larger. Trapezoidal grid area, used in the main simulations, is a
third quantity and need not equal either of these areas.

Since $\gamma_c<\alpha$, M3 meets (9.3) and (9.4). Its area exceeds (9.5) by
the factor $\log(1/\gamma)/\log(1/\alpha)$ in the limit for balanced classes:
2.1–2.9 at $\alpha=.05$ for 10 to 5,000 per class (.141 against .058 at 100
per class). This is the first quantitative statement of M3's distance from a
lower bound, and it isolates the cause. On this path only the two end order
statistics matter, and ELL has spent the class budget equally over all $n$ of
them. A band that put all of $\alpha_c$ on the end order statistic would
attain (9.5) here and be useless elsewhere. The ratio
$\log(1/\gamma)/\log(1/\alpha)$ is therefore the price, at the corners, of
equal local levels; a local-level profile $\gamma_i$ that is larger at the
ends, calibrated by the same exact recursion, trades interior width for
corner width along that axis and preserves the theorem.

## 10. Hybrid cut points with exact meanings

The Stage F frontier uses roughly $\lceil\log(M+1)\rceil$ leftmost ranks
and a right saturated run expanded by $\lceil2\sqrt K\rceil$ ranks.
Those are useful empirical choices. We can replace their interpretation
with explicit probability budgets without claiming the entire hybrid
has thereby been calibrated.

### 10.1 Left end: the smallest cut controlling end-gap reach

The auxiliary negative end spacing at FPR zero is
$D\sim\operatorname{Beta}(1,n_0)$, conditional on any observed labels.
Its probability of reaching $k/n_0$ is exactly
$$
 P_*(D>k/n_0)=(1-k/n_0)^{n_0}.
$$
For a fixed $\epsilon\in(0,1)$, the smallest integer cut with reach
probability at most $\epsilon$ is
$$
 \boxed{\quad
 k_L(\epsilon)=
 \left\lceil n_0\{1-\epsilon^{1/n_0}\}\right\rceil
 \le\lceil\log(1/\epsilon)\rceil .
 \quad}                                                   \tag{10.1}
$$
The same Beta law describes the *true* FPR of the largest negative
unconditionally. Thus (10.1) has both a sampling interpretation and an
auxiliary-gap interpretation. Their events are not identical.

A fixed-grid count of auxiliary draws whose end gap reaches a point is
Binomial$(M,p)$ with this $p$. To ensure that *none* of the $M$ end gaps
reaches the unprotected region with probability at least $1-\eta$, one
sufficient choice is $\epsilon=\eta/M$. This explains a $\log M$ scale,
but adds an explicit error budget missing from “take $\log M$.”

Alternatively, $\epsilon=\ell$ controls the reach probability of one draw
at the local-level scale. It does not make the gap irrelevant to the
$\ell$ quantile. If two coupled completion laws differ only on an event
of probability $p$, their CDFs differ by at most $p$, and their quantiles
are bracketed by the other law's levels $q-p$ and $q+p$ (when in $(0,1)$).
A small-probability event can still move a tail quantile.

One may choose (10.1) conditional on a chosen numerical $\ell$ for an
auxiliary diagnostic. Substituting a data-selected $\ell$ into a
fixed-budget sampling claim is not justified without additional accounting.

### 10.2 Right end: an exact margin around the saturated-run boundary

Let $Y_{\min}$ be the smallest observed positive, and define
$$
 S=F(Y_{\min}),\qquad K=\#\{i:X_i<Y_{\min}\}.
$$
The unknown boundary FPR is $1-S$; the observed run length estimates
$n_0S$. Conditional on the positive sample,
$$
 K\mid Y_1,\ldots,Y_{n_1}\sim\operatorname{Binomial}(n_0,S).
 \tag{10.2}
$$
This conditional binomial statement is exact because the threshold uses
only the independent positive sample.

For a **fixed** $\delta\in(0,1/2)$, define the one-sided limits
$$
 s_U(K;\delta)=
 \begin{cases}
 \operatorname{Beta}^{-1}_{1-\delta}(K+1,n_0-K),&K<n_0,\\
 1,&K=n_0,
 \end{cases}
$$
$$
 s_L(K;\delta)=
 \begin{cases}
 \operatorname{Beta}^{-1}_{\delta}(K,n_0-K+1),&K>0,\\
 0,&K=0.
 \end{cases}                                             \tag{10.3}
$$
Then
$$
 P(S>s_U)\le\delta,\qquad P(S<s_L)\le\delta.                \tag{10.4}
$$

**Proposition 10a (the upper boundary bound has a second, fiducial meaning).
[Exact]** Conditional on the merged labels, the auxiliary F-coordinate
$\widetilde S$ of $Y_{\min}$ lies between the $K$th and $(K+1)$th
ascending negative CDF anchors. These have Beta$(K,n_0+1-K)$ and
Beta$(K+1,n_0-K)$ marginals, respectively. Therefore
$$
 P_*(\widetilde S>s_U(K;\delta))\le\delta,\qquad
 P_*(\widetilde S<s_L(K;\delta))\le\delta.                 \tag{10.5}
$$
Use the sentinel values at $K=0,n_0$. This holds for every within-gap
completion, not only uniform spreading.

Thus
$$
 A_R=[\,1-s_U(K;\delta),\,1\,]                             \tag{10.6}
$$
contains the entire true terminal interval $[1-S,1]$ with probability
at least $1-\delta$, and contains the analogous auxiliary interval with
conditional probability at least $1-\delta$. These are two separate
guarantees; their simultaneous intersection can be bounded by $1-2\delta$
without additional information.

Rounding (10.6) outward to the native grid gives an expanded right length
$$
 K_{\rm expanded}=\lceil n_0s_U(K;\delta)\rceil,\qquad
 d_K=K_{\rm expanded}-K.                                  \tag{10.7}
$$
This handles $K=0$ correctly and incorporates the binomial finite-population
factor. For $K/n_0$ bounded away from zero and one,
$$
 d_K=z_{1-\delta}\sqrt{K(1-K/n_0)}+O(1).                  \tag{10.8}
$$
Use the Beta expression for short runs, not this approximation.

For example, at $n_0=500$ and $\delta=.025$:

| Observed $K$ | Exact extra ranks $d_K$ | $\lceil2\sqrt K\rceil$ |
|---:|---:|---:|
| 0 | 4 | 0 |
| 1 | 5 | 2 |
| 5 | 7 | 5 |
| 25 | 12 | 10 |
| 100 | 19 | 20 |
| 250 | 23 | 32 |

**What is optimal here? [Exact, restricted scope]** The upper limit
$s_U$ is pointwise smallest among nonrandomized nondecreasing upper
bounds $b(K)$ with binomial coverage at least $1-\delta$ for every $S$.
If $b(k)<s_U(k)$, choose $S$ strictly between them. Monotonicity implies
failure whenever $K\le k$, but
$P_S(K\le k)>\delta$ by the defining binomial inversion. This contradicts
coverage. For $k=n_0$, validity at $S=1$ forces $b(n_0)=1$.

This is optimality for enclosing a **single unknown boundary**, not for
minimizing expected ROC-band area or calibrating the hybrid. Randomized
bounds, nonmonotone confidence rules, and a different loss are outside
the assertion.

### 10.3 An exact tail-height certificate, using the other boundary limit

Put $D=G(Y_{\min})$. Then $D\sim\operatorname{Beta}(1,n_1)$, so
$$
 d_G=1-\delta_G^{1/n_1},\qquad P(D\le d_G)=1-\delta_G.
$$
On $\{S\ge s_L(K;\delta_F),\,D\le d_G\}$, monotonicity gives
$$
 R(t)\ge1-d_G
       \quad\text{for every }t\ge1-s_L(K;\delta_F).          \tag{10.9}
$$
The joint event has probability at least
$(1-\delta_F)(1-\delta_G)$: conditional on the positive sample, the
negative-sample limit fails with probability at most $\delta_F$;
then integrate over the positive spacing event.

The distinction matters: **$s_U$ encloses the whole uncertain end-gap
region; $s_L$ identifies a region safely inside it.** The lower-height
claim does not extend to all of (10.6). The certificate in (10.9) can
support a confidence-set construction with its own error accounting;
it is not permission to tighten an arbitrary band for free.

There is a dual left-side anchor. Let $X_{\max}$ be the largest negative
and $P_1$ count positives above it. For fixed budgets $\delta_0,\delta_1$,
take
$$
 a_U=1-\delta_0^{1/n_0},\qquad
 b_L=\operatorname{CP}_{\rm lower}(P_1;n_1,\delta_1).
$$
With probability at least $(1-\delta_0)(1-\delta_1)$,
$$
 R(t)\ge b_L\quad\text{for every }t\ge a_U.                 \tag{10.10}
$$
The proof conditions on the negative sample and applies the independent
positive binomial bound. Using many anchors or choosing the most favorable
one requires simultaneous calibration, not repeated pointwise claims.

### 10.4 From boundary uncertainty to an honest hybrid theorem

Let $E$ be an event on which the chosen floor region encloses the relevant
endpoint-completion region, and suppose $P(E^c)\le\delta_{\rm cut}$.
If one could additionally prove
$$
 P_R\{V(B_F;A^c)\cap E\}\le\alpha_I
       \quad\text{uniformly over the intended class},
$$
then (8.2) would give
$$
 q_R(B_H)\le\alpha_M+\delta_{\rm cut}+\alpha_I.             \tag{10.11}
$$
Equations (10.1)–(10.7) supply principled boundary events. The missing
ingredient is the exterior coverage bound, not another interpretation
of a Beta quantile.

For a class with common smoothness bounds, a possible route is to combine
(8.3) on a shrinking interior with exact endpoint brackets. The
root-$n$ approximation must then be uniform down to those moving cuts.
A fixed-interior theorem cannot simply be reused there. For unrestricted
ROC shapes, an unobserved interior feature can defeat a tails-only argument.

### 10.5 What “optimal hybrid cut points” should mean

For a chosen family
$A_{l,u}=[0,l/n_0]\cup[u/n_0,1]$, define the **post-closure** cost
$$
 \Delta W_{l,u}=W(B_{H,l,u})-W(B_F).
$$
It is computable exactly from the observed edges. The corresponding
oracle design problem is
$$
 \min_{l,u}E_R\Delta W_{l,u}
 \quad\text{subject to}\quad
 \alpha_M+P_R\{V(B_F;A_{l,u}^c)\}\le\alpha,                \tag{10.12}
$$
or its supremum-over-shapes version for a stated class. A design using
the exact hybrid risk may improve on this sufficient union-bound constraint.

For a data-dependent policy, put that entire policy inside the
probability in (10.12); fixed-cut marginal risks are not enough.
There is no distribution-free numerical optimizer until the exterior risk
is bounded. The exact boundary cuts are defensible candidates, not the
solution to that larger problem.

Within a declared shifted-$t$ parameter set, (7.1) supplies a different
geometric candidate: use the largest $t_L$ and smallest $t_R$ over that
set. A data-derived parameter set needs its own coverage allowance, and
covering the hook geometry still does not bound all non-hook failures.

### 10.6 The tails-recalibrated trim depth: deterministic monotonicity

The preferred hybrid variant builds the band in two steps on one cloud.
Step one computes the production trim depth $j$ on rows $J$ (possibly
thinned, as in §6.2) and, from it, the exact floor region $A$.
Step two recomputes the trim depth $j_{\rm recal}$ on the
production trim rows outside $A$ and floors $A$ as before. Definitions,
arms, and measurements are in
[`experiments/complement_trim_spec.md`](experiments/complement_trim_spec.md)
and [`experiments/complement_trim_report.md`](experiments/complement_trim_report.md).

**Proposition 10b (restriction of the trim domain). [Exact; derived here]**
Fix any finite cloud with $M\ge2$ draws, the inclusive pointwise ranks
$d_{bk}$ of §5, and a common trim level $a\in(0,1)$. For nonempty
$J'\subseteq J$, define
$$
 D_b(J)=\min_{k\in J}d_{bk},\qquad
 r=\lfloor aM\rfloor+1,\qquad
 j(J)=\max\{1,\min\{D_{(r)}(J),\lfloor M/2\rfloor\}\}.
$$
Then
$$
 D_b(J')\ge D_b(J)\quad\text{for every }b,
 \qquad \boxed{j(J')\ge j(J).}                          \tag{10.13}
$$
In particular, $j_{\rm recal}\ge j$ for $J'=J\setminus A$,
even when $A$ is selected using the data, the entire cloud, and $j$.
No independence or distributional assumption on that selection is needed.

*Proof.* Removing terms from a minimum cannot decrease it. Consequently,
for every threshold $x$,
$$
 \#\{b:D_b(J')\le x\}\le\#\{b:D_b(J)\le x\}.
$$
At $x=D_{(r)}(J')$, the left count is at least $r$, so the right
count is at least $r$ and $D_{(r)}(J)\le D_{(r)}(J')$.
The common clipping function is nondecreasing, proving (10.13).
This argument is pointwise in the realized cloud and region, so it also
covers adaptive selection, ties, and quantile clipping. $\square$

If $J'$ is empty, the runner returns the original hybrid and sets
$j_{\rm recal}=j$, giving equality. An alternative mathematical convention
$\min\varnothing=M$ would give $j(\varnothing)=\lfloor M/2\rfloor$ and
also preserve the inequality, but that is not the implemented fallback.
Equality is possible even for a strict subset, because the selected
order statistic or its clipped value need not change.

**Implementation consequence.** `scripts/complement_trim/core.py`
uses the same labels, draw count, seed, and trim level in both Rust calls,
and obtains the complement by filtering the original production rows.
The Rust cloud is generated independently of the trim rows, with a random
stream indexed by draw. The two calls therefore have identical stored
clouds, even across thread counts. Ranking, depth minima, quantile
selection, and clipping use integer ranks. Float32 rounding can create
ties but cannot invalidate the proof on the common stored cloud.
Thus `max(j, j_recalibrated)` is mathematically redundant for this
implementation. It can be removed; an assertion of the inequality would
diagnose violations of the same-cloud/subset contract more directly than
silently substituting the original tube. The 88,800 builds without a binding
maximum are an implementation check, not the basis of the theorem.
Changing the cloud, draw count, rank convention, level, or using trim
domains that are not nested falls outside this result.

**Corollary 10c (nesting of the complete hybrid). [Exact]** Hold the
cloud, empirical counts, M3 band, and floor region $A$ fixed. Then
$$
 B_{\rm recal}\subseteq B_{\rm hybrid},\qquad
 W(B_{\rm recal})\le W(B_{\rm hybrid}).                  \tag{10.14}
$$
Indeed, increasing $j$ raises the raw lower order statistic and lowers
the raw upper order statistic at every output column, including columns
omitted from trimming. The CP-form upper allowance also decreases:
its quantile level $1-j/(M+1)$ decreases. Zeroing the same lower-edge
coordinates, taking pointwise maxima with those upper allowances, and
the running maximum preserve this nesting. Taking the hull with the same
M3 band on the same $A$, followed by reverse cumulative minima for lower
edges and forward cumulative maxima for upper edges, also preserves it.
Thus coverage of the recalibrated hybrid implies coverage of the original
hybrid for each coupled realization, while the reverse need not hold.
Under widening, both hybrids still contain M3 on $A$, so the regional
error bound of §8 survives. Tightening also preserves nesting, because
forward maxima and reverse minima preserve the same edge orderings, but
does not generally preserve M3 containment on $A$ (§10.7). Their edges
need not coincide on $A$; absence of added in-region misses in an experiment
is not a universal consequence of nesting.

**Corollary 10d (monotonicity of the implemented left-cut criterion).
[Exact]** The implemented left cut uses the fixed-parameter function
$$
 h(k,q)=P\{\operatorname{Binomial}(M,p_k)\ge q\},\qquad
 p_k=(1-k/n_0)^{n_0},\qquad
 k_L(q)=\min\{k:h(k,q)\le\epsilon\}.
$$
For $q'\ge q$, $h(k,q')\le h(k,q)$ at every $k$, hence
$k_L(q')\le k_L(q)$. The right cut does not depend on $q$, so
$A(q')\subseteq A(q)$. In particular, the region frozen at $j$ still
satisfies this numerical binomial-tail criterion at $j_{\rm recal}$.
This is the count-based refinement discussed after (10.1), not (10.1)
itself, whose fixed-budget cutoff has no $j$ argument.

This corollary does **not** turn a plug-in tail probability into a
conditional or unconditional error guarantee for a cutoff selected from
the same cloud. For fixed $k$, the count of end gaps reaching $t_k$ has
the stated binomial law; conditioning on a cloud-selected $j$ or $k$
does not preserve that law in general. Nor does the count alone identify
which draw supplies the lower order statistic without an additional
ordering argument. These limitations do not affect (10.13) or (10.14).
The [two-jump obstruction](hybrid_band.md) rules out a uniformly small exterior error for the default tightened hybrid.

### 10.7 Tightened closure: the hull's coverage at less width

The hybrid's region hull, before closure, is
$\tilde L=\min(L_F,L_M)\mathbb 1_A+L_F\mathbb 1_{A^c}$ and
$\tilde U=\max(U_F,U_M)\mathbb 1_A+U_F\mathbb 1_{A^c}$ on the grid. Both
pieces are monotone, but $\tilde L$ can step down entering the right region
and $\tilde U$ can step down leaving the left region. Widening (§8)
encloses the hull. The default production closure instead uses the shape
tightening of §8:
$$
 L_T(t_k)=\max_{i\le k}\tilde L(t_i),\qquad
 U_T(t_k)=\min_{i\ge k}\tilde U(t_i).
$$

**Proposition 10e (tightened closure). [Exact; derived here]**
For every grid band built this way, every data-dependent region $A$, and
every nondecreasing truth $R$:

1. $\{L_T\le R\le U_T\ \text{on the grid}\}=\{\tilde L\le R\le\tilde U\ \text{on the grid}\}$.
2. If $L_F$ and $U_F$ are nondecreasing, then
   $L_W\le\tilde L\le L_T\le L_F$ and $U_F\le U_T\le\tilde U\le U_W$, with
   $W$ the widened band. In particular $L_T\le U_T$.
3. The hybrid inequality (8.2) holds with $B_T$ in place of $B_H$.

*Proof.* (1) $L_T\ge\tilde L$ and $U_T\le\tilde U$ give one inclusion. For
the other, if $\tilde L(t_i)\le R(t_i)$ for all $i$, then for $i\le k$,
$\tilde L(t_i)\le R(t_i)\le R(t_k)$; take the maximum over $i\le k$. The upper
edge is symmetric. (2) $\tilde L\le L_F$ pointwise and $L_F$ is
nondecreasing, so $\max_{i\le k}\tilde L(t_i)\le\max_{i\le k}L_F(t_i)=L_F(t_k)$;
the widened edge is a reverse cumulative minimum of $\tilde L$ and so lies
below it. The upper edge is symmetric, and $L_F\le U_F$ closes the chain.
(3) By (1), $B_T$ misses exactly when the unclosed hull misses, and the proof
of (8.2) uses only the hull. $\square$

The production raw and recalibrated edges are pointwise order statistics of
monotone curves, a zeroed prefix, and running maxima, so they are
nondecreasing, and (2) applies. Consequently

$$
 q_R(B_T)-q_R(B_W)=P_R\{B_W\text{ covers},\ \text{the hull misses}\}\ \ge0 .
$$

These are replicates where the truth leaves the hull but is covered by the
extra room from widening. Widening can propagate that room outside $A$:
lower edges left of the right region, upper edges right of the left region.
Nothing bounds the coverage difference; the
[closure/split experiment](experiments/closure_split_spec.md) measures it.
Tightening preserves domination of its fiducial parent and the whole-band
inequality (8.2), but not an M3-only regional miss cap.

**Regional scope and exterior identity. [Exact; derived here]** At a column
outside $A$, the hull equals the fiducial parent. Proposition 10e(2)
sandwiches the tightened band between them, so $B_T=B_F$ there. Thus the
native-grid exterior miss events are identical. Inside $A$, tightening can
propagate an exterior violation into the region even when M3 covers globally.
For example, let $A=\{0,3,4\}$ on five columns, take monotone parent edges
$L_F=(0,.2,.6,.6,1)$ and $U_F=(.8,.9,.95,1,1)$, and a hull partner $[0,1]$
everywhere. The monotone truth $(0,.2,.4,.5,1)$ lies in that partner globally,
but tightening yields $L_T=(0,.2,.6,.6,.6)$ and misses at index 3 in $A$.
The hull already missed at exterior index 2, so simultaneous coverage is
unchanged. This counterexample refutes a general regional-containment
argument; it is not a measured ELL miss probability. The regional cap in
§8 applies to the hull and widened band. For tightening, only the whole-band
bound, including the parent exterior term, follows from this argument.
The same distinction holds separately for upper and lower misses.

The current algorithm, its empty-complement fallback, and the full-grid
floor case are specified in [`hybrid_band.md`](hybrid_band.md). A full-grid
floor returns the hull of the fiducial and M3 bands, equal to M3 only when
M3 contains its fiducial partner.

## 11. Width and the Monte Carlo layer

### 11.1 First-order width and its limits

Under the interior-calibrated regime of Theorem 7,
$$
 U_{\rm raw}(t)-L_{\rm raw}(t)
   =\frac{2c_a}{\sqrt{n_1}}\sigma(t)+o_p(n_1^{-1/2})
$$
uniformly on $I$, and
$$
 \int_I(U_{\rm raw}-L_{\rm raw})
   =\frac{2c_a}{\sqrt{n_1}}\int_I\sigma(t)\,dt
       +o_p(n_1^{-1/2}).                                  \tag{11.1}
$$
Both sampling errors enter
$$
 v(t)=\frac{R(t)(1-R(t))}{n_1}
         +\frac{R'(t)^2t(1-t)}{n_0}.
$$
This quadratic combination helps explain why direct ROC inference can
be slimmer than projecting two separately protected CDFs. For
$$
 a_t=\sqrt{R(t)(1-R(t))/n_1},\qquad
 b_t=R'(t)\sqrt{t(1-t)/n_0},
$$
$$
 \sqrt{a_t^2+b_t^2}\le a_t+b_t
                \le\sqrt2\sqrt{a_t^2+b_t^2}.              \tag{11.2}
$$
This compares local uncertainty geometries **with equal multipliers**.
M3 and fiducial bands use different simultaneous cutoffs and finite-sample
constructions; (11.2) is not a universal factor bound between their widths.

For full bracketing, (3.5) bounds the completion cost without smoothness.
For a hybrid hull *before closure*, the added width is exactly
$$
 \int_A\big[
   \max(U_F,U_M)-\min(L_F,L_M)-(U_F-L_F)
 \big]\,dt.                                               \tag{11.3}
$$
Widening closure can add more outside $A$. The area cost is not generally
bounded by “tail height times selected strip length,” and a putative
global $Q(1/n_0+1/n_1)$ hybrid-cost inequality ignores F-axis uncertainty
and closure propagation.

WH and KS remain useful width comparators. Neither is a universal
lower or upper mathematical bound on this method, and M3's observed
width advantage over KS is not pointwise dominance for every dataset.

### 11.2 Finite-cloud approximation

Let $Q_n$ be the conditional cloud law and $F_{n,k}$ its marginal CDF at
column $k$. For the empirical marginal CDF $\widehat F_{M,k}$,
$$
 P_*\left\{\max_{k\le K}\sup_x
       |\widehat F_{M,k}(x)-F_{n,k}(x)|>\eta\right\}
       \le2K e^{-2M\eta^2}.                               \tag{11.4}
$$
This is DKW at each column followed by a union bound; no independence
across columns is assumed. In the regular-interior regime, it makes
marginal rank error vanish when $M/\log K\to\infty$. Convergence of the
depth cutoff additionally uses its continuity and the empirical
distribution of draw depths, not just marginal ranks.

At a fixed column and a fixed population quantile of the continuous cloud
law with lower-tail probability $p$, the number of draws below that
threshold is Binomial$(M,p)$.
For example,
$$
 P_*(\text{no tail draw})=(1-p)^M.
$$
Thus $Mp$ controls resolution of a fixed tail, while (11.4) controls
absolute marginal-CDF error. At an untied column the selected $j$-th order
statistic instead has exactly $j-1$ cloud values below it. The nominal
rank level $\ell=j/(M+1)$ is not an exact fresh-draw tail probability when
$j$ is selected using the cloud; $M\ell$ is a resolution heuristic.

Cloud storage in float32 operates on TPR values, not probability ranks.
Comparing its spacing with $1/M$ does not bound its effect on order
statistics or depth: rounding can create ties. A numerical assessment
should compare the same generated cloud before and after conversion,
including changes in ties, trim depths, and band edges over the supported
sample sizes and significance levels.

Until 2026-11-10 the budget came from a fitted local-level law targeting about
five tail draws, clipped to 2,000–20,000, and each level trimmed only its own
leading rows of a shared cloud. Realized depths sat below the target: 3–5 at
$\alpha=.05$ for $n_0$ from 150 to 5,000, and about 5 at $\alpha=.2$,
$n_0=5{,}000$. For a fixed $j$ and continuous marginal law, the lower-tail
probability at the $j$-th order statistic has a Beta$(j,M+1-j)$ law, giving
relative standard deviation about $j^{-1/2}$ when $j\ll M$. The resulting
45–55% scale is only a heuristic for the adaptive depths here.
In the band this showed up as pointwise edge noise of 3–4.5% of the half-width
and a seed-to-seed standard deviation of mean width of .9–1.6%. Coverage was
not measurably affected (.948 against .950 at 50/50).

The default is now a flat 20,000 draws, trimmed in full at every level. At
$\alpha=.05$ the depth is 21–23 at $n_0=150$, 13–15 at 500, 9–11 at 1,500 and
8–9 at 5,000; the seed standard deviation of mean width is .45–.66% and mean
width is .4–.7% smaller. Two properties of the trim remain tied to the depth.
Integer depths make the realized trimmed fraction fall short of $a$, which is
conservative. In the other direction, a tube built from the same draws that
calibrate it has fresh-draw content below its in-sample content, by more when
$j$ is small.

Fresh conditional cloud content can be assessed without in-sample
optimism: build a tube on one auxiliary batch, evaluate whole-curve
inclusion on an independent batch, and use a binomial confidence bound
for its $Q_n$-miss probability. Choosing among several candidate tubes
requires simultaneous validation bounds or another independent batch.
This certifies conditional cloud content only, not population coverage.

### 11.3 Short verification experiment

The reproducible
theory-check script `experiments/theory_checks_20260905.py` and its
results `experiments/res_theory_checks_20260905.json` (archived at git
`8f904e6`) check:

- the bracket-area formula by two independent calculations, its
  largest-spacing bound, and the shift inequality on 10,726 cases;
- every small merged path for class sizes one through four, strongly
  uneven spacings, and large imbalanced paths;
- a uniform-spacing example attaining ratio $201/202=.99505$ of the bound;
- binomial upper-limit coverage on parameter grids augmented just above
  the confidence-limit jumps, at 12 sample-size/error-level pairs;
- minimality of the integer left cut and the right-margin table in §10;
- positivity of Gaussian covariance matrices for concave, linear,
  and convex ROC examples under three imbalance ratios.

All assertions passed. These are formula and implementation checks,
not a coverage certification of a new fiducial method.
The proofs, rather than the experiment, establish the exact inequalities.

## 12. Exact alternatives and a selection-aware router

### 12.1 M3: the finite-sample anchor

**Proposition 12 (independent marginal pivot composition). [Exact]**
For each class $c$, choose simultaneous bounds on all its own order
statistics,
$$
 b^L_c[i]\le H_c(Z_{c,(i)})\le b^U_c[i],
$$
whose joint event $E_c$ has probability at least $1-\alpha_c$ for every
continuous $H_c$. ELL uses Beta marginal quantiles at a common local level,
calibrated by the uniform-order-statistic crossing probability, not
by treating the ranks as independent.

Take **all** monotone class-CDF completions consistent with these bounds
and the observed sample. Project their Cartesian product through the ROC
map, and use its pointwise outer envelope. On $E_0\cap E_1$, the true
CDF pair belongs to that set, so the envelope covers the full true ROC.
Class independence gives
$$
 P_R(R\in B_{\rm M3})\ge(1-\alpha_0)(1-\alpha_1).           \tag{12.1}
$$
Choose a fixed $\rho\in(0,1)$ and
$$
 1-\alpha_0=(1-\alpha)^\rho,\qquad
 1-\alpha_1=(1-\alpha)^{1-\rho}
$$
to obtain coverage at least $1-\alpha$. Dependence of $\rho$ on fixed
class sizes is allowed; choosing it from observed ranks is not justified
by this product argument alone.

**Explicit form. [Exact]** Order each class by descending score, write
$A=1-F$, $B=1-G$, and let $b^\pm_{c,i}$ be the bounds on the ascending
uniform order statistics $A(X_{[i]})$ and $B(Y_{[j]})$, with sentinels
$b^-_{1,0}=0$, $b^+_{1,n_1+1}=1$. Let $p_i$ count positives ranked above
$X_{[i]}$, $p_0=0$. The envelope above is
$$
 \begin{aligned}
 U(t)&=b^+_{1,\,p_{i_U(t)}+1},& i_U(t)&=\min\{i\ge1:b^-_{0,i}\ge t\}
       \quad(U=1\text{ if none}),\\
 L(t)&=b^-_{1,\,p_{i_L(t)}},& i_L(t)&=\#\{i:b^+_{0,i}<t\}.
 \end{aligned}                                              \tag{12.1d}
$$
Both edges are index gathers on precomputed arrays. The proof is two chains
of monotone inequalities. If $A(X_{[i]})\ge b^-_{0,i}\ge t$ then
$Q_F(1-t)\ge X_{[i]}$, so
$R(t)\le B(X_{[i]})\le B(Y_{[p_i+1]})\le b^+_{1,p_i+1}$. If
$A(X_{[i]})\le b^+_{0,i}<t$ then $Q_F(1-t)\le X_{[i]}$, so
$R(t)\ge B(X_{[i]})\ge B(Y_{[p_i]})\ge b^-_{1,p_i}$. The one delicate case,
$A(X_{[i]})=t$ with $Q_F(1-t)<X_{[i]}$, needs a sample point at the right end
of an interval of zero $F$-mass and has probability zero simultaneously over
$t$. The full proof is Lemma 1 of [`ell_band.md`](ell_band.md). It holds at
every real $t$, uses no continuity of $R$, and covers $R(0)>0$.

The chains show which events each edge uses. With
$E_c^-=\{\text{all lower bounds of class }c\text{ hold}\}$ and $E_c^+$ the
upper-bound event,
$$
 \{R\le U\ \forall t\}\supseteq E_0^-\cap E_1^+,\qquad
 \{R\ge L\ \forall t\}\supseteq E_0^+\cap E_1^-.            \tag{12.1e}
$$
The intersection of the two right sides is $E_0\cap E_1$, which gives (12.1)
again, and (12.1e) is the event-level form of the corner pairing in §12.1a.

**Proposition 12i (each direction separately). [Exact]** For M3 built from
ELL class bands at class levels $\alpha_0,\alpha_1$ with
$(1-\alpha_0)(1-\alpha_1)=1-\alpha$, and every continuous $F,G$,
$$
 \boxed{\quad
 P_R\{V^+(B_{\rm M3})\}\le1-\sqrt{1-\alpha},\qquad
 P_R\{V^-(B_{\rm M3})\}\le1-\sqrt{1-\alpha}.
 \quad}                                                     \tag{12.1f}
$$
*Proof.* Uniform order statistics are nondecreasing functions of independent
variables and so are associated (Esary–Proschan–Walkup 1967). $E_c^-$ is an
increasing event and $E_c^+$ a decreasing one, so
$P(E_c)\le P(E_c^-)P(E_c^+)$. The reflection $u\mapsto1-u$ maps $U_{(i)}$ to
$1-U_{(n+1-i)}$ and ELL bounds satisfy $b^+_i=1-b^-_{n+1-i}$, so
$P(E_c^-)=P(E_c^+)\ge\sqrt{1-\alpha_c}$. By (12.1e) and class independence,
$P(V^+)\le1-P(E_0^-)P(E_1^+)\le1-\sqrt{(1-\alpha_0)(1-\alpha_1)}$. The lower
edge is symmetric. $\square$

This is the finite-sample, distribution-free counterpart of (6.5): the same
association argument, applied to the pivots instead of the limiting Gaussian
process, gives the same upper bound $1-\sqrt{1-a}$ on each direction. It does
not make the two directions equal, and it has no lower-bound half; measured
directional rates are far below it (the main suite has above-band misses about
twice as frequent as below-band misses at $\alpha=.5$ under imbalance). The
proof uses the symmetry $b^+_i=1-b^-_{n+1-i}$, so it holds for ELL and KS
class bands and fails for an asymmetric boundary family unless
$P(E_c^-)$ and $P(E_c^+)$ are computed separately.

**Corollary 12j (one-sided bands). [Exact; not implemented]** Let
$P_n^-(\gamma)=P\{U_{(i)}\ge b^-_i(\gamma)\ \forall i\}$, a one-sided
non-crossing probability that the same recursion computes with the upper
bounds set to one. Choose $\gamma'_c$ with
$P^-_{n_c}(\gamma'_c)\ge1-\alpha_c$. Then the upper edge of (12.1d) built from
$b^-_0(\gamma'_0)$ and $b^+_1(\gamma'_1)$ satisfies
$P_R\{R\le U\ \forall t\}\ge1-\alpha$, and the mirrored lower edge satisfies
the same statement for $R\ge L$. Only (12.1e) and independence are used.
Because the one-sided calibration protects half as many constraints,
$\gamma'_c>\gamma_c$, and a one-sided band at level $\alpha$ is strictly
inside the corresponding edge of the two-sided band. This is the right object
for claims of the form "TPR is at least $L(t)$ at every FPR," and by
Proposition 12i the two-sided band at level $\alpha$ already delivers each
such claim at level $1-\sqrt{1-\alpha}$.

**Calibration is a certificate, not an estimate. [Exact]** The theorem needs
only that the level used satisfies $P_{n_c}(\gamma_c)\ge1-\alpha_c$ for the
bound arrays actually used. How a candidate level was proposed is irrelevant.
Three consequences:

- A level taken from a table, an interpolant, an asymptotic formula, or
  another implementation is valid once one exact evaluation of $P_n$ with the
  local quantile routine passes. Shading a predicted level down by $e^{-s}$
  widens each class bound by about $s/z_\gamma^2$ in relative terms
  ($dz/d\log\gamma\approx-1/z$), under 0.1% at $s=.01$, $\alpha=.05$. A
  shipped table must never be used without that check, since a different
  Beta-quantile routine changes the arrays.
- Every term of the recursion is nonnegative, so dropping terms (truncating
  binomial transitions whose remaining mass is negligible) yields a certified
  lower bound on $P_n$. A level that passes the truncated check passes the
  exact one. This reduces the cost per evaluation from about $n\,w^2$ to about
  $n\,w$ times the retained increment range, with $w\asymp\sqrt n$ the live
  window.
- Roundoff is the only uncertified step. The relative error of a sum of
  nonnegative products grows with the depth of the operation chain, roughly
  $2n(w+c)\epsilon_{\rm mach}$, about $10^{-9}$ to $10^{-8}$ at $n=10^4$,
  which is the size of the fixed $10^{-9}$ target margin. A margin that scales
  with that bound closes the gap at no measurable width cost.

The calibrated level decays like $\alpha_c/(\log n\log\log n)$, not
$\alpha_c/n$: $\gamma^*\log n\log\log n/\alpha_c$ is .146, .140, .128, .12 at
$n=30$, 100, 1,000, 10,000 for $\alpha=.05$ and .23 at $\alpha=.5$. This is
the normalization of the minimum-$p$-value local-level asymptotics of
Gontscharuk, Landwehr and Finner (2016, *Bernoulli*); the citation and its
constant should be checked against the source before use, and the measured
ratio is still far from any limit at these sizes.

Numerical calibration must preserve the target crossing probability
within a conservative numerical tolerance; the theorem is about the
calibrated pivot event, not unchecked floating-point exactness.

The [M3 implementation](../src/studroc_paper/methods/m3_band_rs.py)
performs this order-statistic composition with conservative quantile and
endpoint conventions. The theorem uses continuous *original class
CDFs*. Do not apply a continuous-CDF pivot directly to $R(W)$, because
the placement CDF $R$ may have atoms. Randomized ties are handled
through §2's continuous augmentation.

M3 can overcover because projection discards information and a failed
marginal-CDF event need not cause any ROC miss. At large alpha this
overcoverage is substantial in measured cases. The exact theorem does
not say it is close to nominal, minimal-width, directionally balanced,
or uniformly slimmer than KS.

**Known negative distribution.** If $F$ is known, the placement values
$W_j=1-F(Y_j)$ are observed iid draws from $R$. The problem reduces to
a one-sample CDF band, and the negative-class variance term vanishes.
An honest one-sample construction that allows atoms then gives an honest
ROC band directly. This is a useful stronger-guarantee special case,
not a justification for treating an estimated $F$ as known.

### 12.1a M3 as a bracket hull and width bounds for a specified region family

**Proposition 12g (auxiliary-set form). [Exact; derived here]** Let
$\mathcal A$ be any measurable set of spacing pairs chosen without reference
to the labels, and let $B_{\mathcal A}(\lambda)$ be the pointwise hull of the
full brackets $\mathcal B_\lambda(s)$ of §3.1 over $s\in\mathcal A$. Then for
every $R$,
$$
 P_R\{R\in B_{\mathcal A}(\Lambda)\}\ge\mathsf P(\mathcal A).      \tag{12.1a}
$$

*Proof.* By (12.9) the labels are a deterministic function of $R$ and the true
own-class spacing pair $S^{\rm true}\sim\mathsf P$, and
$R\in\mathcal B_\Lambda(S^{\rm true})$ always. On
$\{S^{\rm true}\in\mathcal A\}$ that bracket is one of those in the hull.
$\square$

M3 is the case in which $\mathcal A$ is a product of two order-statistic
rectangles: "all monotone completions consistent with the class bounds" is
exactly the hull of brackets over anchors inside the rectangle. This puts the
two methods on one axis. M3 fixes an auxiliary set of probability at least
$1-\alpha$ before the labels are seen and takes a bracket hull. The production
fiducial method instead selects a depth using completed curves in ROC space
conditional on the observed rank path, then reports a pointwise rank tube.
Its in-sample content statement is only on the trim columns (§5), and the
tube is not generally the retained curves' envelope. Label-dependent selection
prevents the fixed-set guarantee (§12.5); choosing one completion per draw
adds the issue of §3.1. Within the fixed auxiliary-set framework, changing
that set offers one way to improve M3 while retaining the coverage argument.

**One-sided statistics and the pairing that matters.** Write
$A_{c,i}$ for class $c$'s true anchors in ROC coordinates and $\beta_{c,i}$ for
the Beta$(i,n_c+1-i)$ CDF. Put
$$
 T_c^{L}=\max_i\,-\Phi^{-1}\{\beta_{c,i}(A_{c,i})\},\qquad
 T_c^{U}=\max_i\,\Phi^{-1}\{\beta_{c,i}(A_{c,i})\},
$$
the largest lower-side and upper-side excursions in normal-score units, and let
$x_+=\max(x,0)$. The M3 upper edge at $t$ reads only *lower* bounds on negative
anchors and *upper* bounds on positive anchors; the lower edge reads the other
two. So the upper edge is governed by the pair $(T_0^L,T_1^U)$ and the lower
edge by $(T_0^U,T_1^L)$. The pairs $(T_0^L,T_1^L)$ and $(T_0^U,T_1^U)$ move the
two class CDFs the same way and largely cancel in the ROC. M3's rectangle
spends probability on all four corners of each class pair, and only two of
them cost width.

**Proposition 12h (lower-set composition). [Exact; derived here]** Let
$\mathcal D\subset[0,\infty)^2$ be a closed lower set: $(x,y)\in\mathcal D$ and
$x'\le x$, $y'\le y$ imply $(x',y')\in\mathcal D$. For $(x,y)$ let
$U_{x,y}$ be the M3 upper edge built from the one-sided bounds
$A_{0,i}\ge\beta_{0,i}^{-1}(\Phi(-x))$ and $A_{1,j}\le\beta_{1,j}^{-1}(\Phi(y))$,
and $L_{x,y}$ the lower edge from the mirrored bounds. Define
$$
 U_{\mathcal D}=\sup_{(x,y)\in\mathcal D}U_{x,y},\qquad
 L_{\mathcal D}=\inf_{(x,y)\in\mathcal D}L_{x,y}.
$$
Then
$$
 P_R\{L_{\mathcal D}\le R\le U_{\mathcal D}\}\ \ge\
 \mathsf P\{(T^L_{0+},T^U_{1+})\in\mathcal D,\ (T^U_{0+},T^L_{1+})\in\mathcal D\},
                                                              \tag{12.1b}
$$
and the right side is distribution-free. Since the edges are monotone in
$(x,y)$, the supremum and infimum are attained on the upper boundary of
$\mathcal D$. For a staircase $\mathcal D=\bigcup_k[0,x_k]\times[0,y_k]$ the
band is the hull of finitely many M3 compositions, and the right side of
(12.1b) is a signed sum of products of two-sided non-crossing probabilities
with unequal one-sided levels, which the existing exact dynamic program
evaluates. M3 corresponds to the rectangle
$\mathcal D=[0,z_{\gamma_0}]\times[0,z_{\gamma_1}]$, where
$z_\gamma=\Phi^{-1}(1-\gamma)$; it is the square $[0,c]^2$ when the two
calibrated cutoffs agree.

*Proof.* On the event in (12.1b), the true anchors satisfy the one-sided bounds
of some $(x,y)\in\mathcal D$ for the upper edge and of some
$(x',y')\in\mathcal D$ for the lower edge. The composition argument of
Proposition 12 uses, for each edge, only those one-sided bounds. $\square$

The region may depend on the class sizes and on $\alpha$, not on the ranks.
A class-level split is the choice of a rectangle's aspect ratio; a curved
region replaces that single choice by an envelope over allocations, so the
allocation adapts to the local ratio of the two sampling errors at each $t$
without reading the data.

**Gaussian width of a region and a necessary bound. [Width approximation; computed]**
In the regular interior, with $a_t,b_t$ as in (11.2) and
$(\cos\varphi_t,\sin\varphi_t)\propto(b_t,a_t)$, the half-width of
$B_{\mathcal D}$ at $t$ is approximated by $h_{\mathcal D}(\varphi_t)\sqrt{a_t^2+b_t^2}$
with the support function
$h_{\mathcal D}(\varphi)=\sup_{\mathcal D}(x\cos\varphi+y\sin\varphi)$.
The square has $h(\varphi)=c(\cos\varphi+\sin\varphi)$, which is (11.2)'s
$a+b$; a quarter disc has constant $h=c$, matching the local quadrature
geometry but not necessarily the direct ROC cutoff. If the joint event in
(12.1b) has probability at least $1-\alpha$, so does membership of its first
excursion pair in $\mathcal D$. Since $\mathcal D$ lies in the half-plane
$x\cos\varphi+y\sin\varphi\le h_{\mathcal D}(\varphi)$, necessarily
$$
 h_{\mathcal D}(\varphi)\ \ge\
 Q_{1-\alpha}\{\cos\varphi\,T^L_{0+}+\sin\varphi\,T^U_{1+}\}.       \tag{12.1c}
$$
This is a necessary support-function bound for the region family in
Proposition 12h. It uses only one of the two excursion pairs, so it does not
establish an attainable optimum satisfying the joint two-edge requirement.
Its interpretation as a half-width bound uses the Gaussian approximation
above; it is not a finite-sample width theorem for every composition of CDF
bands.

Calibrated multipliers (400,000 simulated order-statistic vectors per class;
both edge pairs jointly; half-width at $a_t=b_t$ in units of
$\sqrt{a_t^2+b_t^2}$):

| $n_0=n_1$, $\alpha$ | Square (M3) | $\ell_4$ region | Quarter disc | Lower bound for this region family (12.1c) | Fiducial tube |
|---|---:|---:|---:|---:|---:|
| 50, .05 | 4.53 | 3.92 | 3.68 | 3.57 | 2.90 |
| 500, .05 | 4.86 | 4.25 | 4.05 | 3.96 | 3.16 |
| 500, .5 | 3.56 | 3.19 | 3.06 | 2.98 | 2.18 |

The fiducial column is the normal score of the realized local level. Where one
class dominates ($\varphi=0$ or $\pi/2$) the disc is 15–22% wider than the
square and the $\ell_4$ region 3–7% wider.

The calculations support three limited comparisons.

- At these three settings, the estimated support-function bound permits at
  most about 16–21% narrowing relative to the square within this region
  family, under the Gaussian width approximation. The fiducial multipliers
  are a further 20–27% below that bound. This suggests a cost from using
  class maxima without ROC pairing information; it is not universal
  optimality over separately protected CDF constructions. Direct ROC
  inference, including test inversion (§12.2), is a possible route beyond
  this family.
- The gain is local to where the classes contribute comparably. On paired
  bands (300 replicates per cell, staircase with 24 steps) the $\ell_4$ region
  has area .92–.96 of M3 on the diagonal and binormal AUC .8 at balanced sizes,
  .95–1.00 at binormal AUC .95, and 1.02–1.08 on a shifted $t_2$ pair; at
  900/100 it is .96–1.06. The quarter disc reaches .89 on the diagonal at
  500/500 and 1.16–1.21 on the shifted $t_2$ pair. This reproduces the mixed
  screen of the Fisher-product region with a better exchange rate, because only
  the two harmful corners are rounded.
- Where one class dominates, the tested rounded regions were wider than the
  square. This supports retaining the current floor over those alternatives;
  it does not establish optimality of the square among all regions or class
  allocations.

### 12.2 Direct test inversion: exactness without two-CDF rectangles

**Proposition 12a (testing one named ROC). [Exact]** For a fixed candidate
$R_0$, Proposition 1 specifies the complete null rank experiment.
Generate independent rank datasets from that law. Any statistic applied
symmetrically to the observed and simulated datasets gives an exchangeable
Monte Carlo rank test. With a fixed statistic and $B$ simulations, a
conservative upper-tail p-value is
$$
 p_{R_0}=
 \frac{1+\#\{b:T(\Lambda_b)\ge T(\Lambda_{\rm obs})\}}{B+1}.
 \tag{12.2}
$$
If the statistic itself is estimated from the simulation collection,
the whole operation must be permutation-equivariant; give the observation
the same role as each simulated dataset. Independent nested randomization
can be included symmetrically.

This is the exact-test route behind
[global rank envelopes](https://arxiv.org/abs/1307.0239).
It is not the ordinary fiducial experiment: there only the auxiliary
cloud is conditionally iid, and the truth is not another exchangeable draw.

Invert valid tests over the entire intended ROC class:
$$
 \mathcal C(\Lambda)=\{R:p_R(\Lambda)>\alpha\}.
$$
Then $P_R\{R\in\mathcal C\}\ge1-\alpha$, and any measurable outer band
containing every curve in $\mathcal C$ is honest. There is no multiplicity
penalty for the number of candidate curves: coverage only requires that
the one true curve not be rejected.

The hard part is computing a sufficiently tight certified **outer**
envelope over an infinite shape class. A finite library, local
optimization, or inner approximation can omit the true curve and lose
the theorem. Sections 12.6–12.7 give a conservative solution for
likelihood-ratio inversion, with an explicit efficiency limitation.
They do not yet solve efficient inversion of Monte Carlo rank tests.
Fiducial geometry can guide search without restricting the accepted set.

Passing a fitted-curve goodness-of-fit test does not certify a composite
shape class or establish noninferiority. Sample splitting alone does not
convert that logical implication into a theorem.

### 12.3 Router validity depends on selected errors

A router returns either $B_F$ or $B_M$, not their hull. If
$r(\Lambda)\in\{F,M\}$,
$$
 q_R(B_{\rm route})
 =P_R(r=F,V(B_F))+P_R(r=M,V(B_M))
 \le P_R(r=F,V(B_F))+\alpha_M.                             \tag{12.3}
$$
The selected fiducial term needs control. Marginal coverage estimates
for the two methods do not establish it. In contrast, a localized hull
inherits the direct containment argument (8.2).

AUC is $\int R=1-EW$. Fixing this single mean leaves endpoint mass,
curvature, gap geometry, and tail run distributions largely unrestricted.
It cannot identify the failure mechanism. Experiments also place bad
slivers outside the original high-AUC wedge.

The missing-mass construction gives a selection-aware warning. For its
alternative and baseline, with $w=(1-\pi)^{n_1}$,
$$
 q_{R_\pi}(B_{\rm route})
 \ge w\,P_0\{r=F,\ \exists t<1:L_F(t)>1-\pi\}.              \tag{12.4}
$$
On an unseen sliver, the router sees exactly the baseline data law.
A rank diagnostic can be useful, but cannot reveal mass that was not
observed. This does not prove every adaptive router is impossible;
it states the risk any honest one must accommodate.

### 12.4 A precise wedge definition and a precise optimization

For a stated class $\mathcal R$ and true AUC $A$, define
$$
 \mathcal W_{\mathcal R}
 =\left\{(A,n_0,n_1):
   \sup_{\substack{R\in\mathcal R\\\int R=A}}
       q_R(B_F)>\alpha\right\}.                           \tag{12.5}
$$
This worst-case unsafe set is useful even if it has no simple wedge
shape. Replacing true AUC by its estimate creates a selection problem;
it is not just a noisier lookup of the same theorem.

For a practical empirical router, useful features include both class
sizes, $K$, the top-positive run, realized depth $j$, and a bracket or
local-completion sensitivity measure. A declared-family hook score may
be added as a model-specific feature. None is presently a uniform safety
certificate.

To define “optimal,” specify a distribution over shapes, routing
features $Z_{\rm route}$, and a loss. For expected width plus $\kappa$
times failure, define conditional quantities
$$
 w_j(z)=E\{W(B_j)\mid Z_{\rm route}=z\},\qquad
 q_j(z)=P\{V(B_j)\mid Z_{\rm route}=z\}.
$$
The Bayes-optimal switch to M3 is exactly
$$
 \kappa\{q_F(z)-q_M(z)\}>w_M(z)-w_F(z).                    \tag{12.6}
$$
These are conditional risks under the chosen design distribution, not
differences of separately maximized worst-case risks. Uniform honesty
requires $\sup_{R\in\mathcal R}q_R(B_{\rm route})\le\alpha$ with the
entire router inside the probability.

A split-sample path could work as follows: an independent pilot produces
a shape-class confidence set containing the truth with probability
$1-\delta$, and the inference-sample branch is valid at error
$\alpha-\delta$ uniformly over every curve in that selected set,
conditional on the pilot. Then total error is at most $\alpha$.
The present fiducial theory does not yet supply those finite-sample
class-uniform branch guarantees.

### 12.5 The full-bracket probability is a likelihood, not a confidence level

Write $\mathsf P$ for the product of the auxiliary spacing laws,
$S=(S^0,S^1)$, and $\mathcal B_\lambda(S)=[r^-_\lambda,r^+_\lambda]$
for the **single-draw full bracket** of §3.1. This section concerns
whole-curve inclusion in that bracket, not inclusion in the pointwise
hull of several brackets. Denote the rank likelihood by
$\mathscr L_R(\lambda)=P_R(\Lambda=\lambda)$, reserving $p$-values for
tests. The candidate $R$ can have atoms at either endpoint or interior
jumps, with the conventions of §1.

**Proposition 12b (bracket–likelihood identity). [Exact; derived here]**
For every fixed candidate $R$ and merged label path $\lambda$,
$$
 \boxed{\quad
 \mathsf P\{R\in\mathcal B_\lambda(S)\}
       =\mathscr L_R(\lambda).
 \quad}                                                   \tag{12.7}
$$
Consequently, if $S^{\rm true}$ denotes the true own-class spacing pair
and $\mathscr L_R(\lambda)>0$,
$$
 \frac{d\mathcal L_R(S^{\rm true}\mid\Lambda=\lambda)}
      {d\mathsf P}(s)
 =\frac{\mathbf1\{R\in\mathcal B_\lambda(s)\}}
        {\mathscr L_R(\lambda)}.                          \tag{12.8}
$$

*Proof.* Let $p_i$ count positives before negative $i$ in $\lambda$.
Generate the auxiliary anchors $u_1<\cdots<u_{n_0}$ and
$v_1<\cdots<v_{n_1}$ independently. The $u_i$ almost surely avoid every
jump of the fixed CDF $R$. Monotonicity and (3.2) imply
$$
 R\in\mathcal B_\lambda(S)
 \quad\Longleftrightarrow\quad
 v_{p_i}\le R(u_i)\le v_{p_i+1}\quad(1\le i\le n_0),        \tag{12.9}
$$
up to null sets, with $v_0=0,v_{n_1+1}=1$. For necessity, approach
$u_i$ from both sides. For sufficiency, bound $R(t)$ between its values
at the surrounding anchors; the first and last gaps use zero and one.
The endpoint bracket includes possible mass at zero, and $R(1)=1$.

The points $Q_R(v_j)$ are ordered iid placements with CDF $R$.
Except for probability-zero boundary equalities,
$Q_R(v_j)\le u_i$ iff $v_j\le R(u_i)$. Thus (12.9) is exactly the
event that merging $u_i$ and $Q_R(v_j)$ gives $\lambda$.
This proves (12.7), including when several positives collapse to a
placement atom. The true own-class anchors give the same construction:
a negative threshold with survival probability $u_i$ has positive
survival probability $R(u_i)$ almost surely. Its labels are therefore
a deterministic function of its spacing pair and $R$.
Conditioning $\mathsf P$ on that event proves (12.8). $\square$

An equivalent integral follows by conditioning on the negative
anchors. Put $k_i=p_{i+1}-p_i$, with $p_0=0,p_{n_0+1}=n_1$:
$$
 \mathscr L_R(\lambda)
 =\frac{n_0!n_1!}{\prod_{i=0}^{n_0}k_i!}
 \int_{0<u_1<\cdots<u_{n_0}<1}
 \prod_{i=0}^{n_0}[R(u_{i+1})-R(u_i)]^{k_i}\,du.           \tag{12.10}
$$
Here $R(u_0)$ means $R(0-)=0$, **not** $R(0)$, and
$R(u_{n_0+1})=1$. The integrand is a multinomial gap probability.
This is the rank likelihood already proposed in the
[method assessment, §7](next_method_ideas.md#7-rank-likelihood-e-values-a-second-exact-route);
(12.7) identifies its relationship to the fiducial brackets.

**Corollary 12c (a strong conditional approximation is impossible).
[Exact]** With total variation defined as $\sup_A|P(A)-Q(A)|$,
$$
 \left\|\mathcal L_R(S^{\rm true}\mid\Lambda=\lambda)
                   -\mathsf P\right\|_{\rm TV}
 =1-\mathscr L_R(\lambda).                               \tag{12.11}
$$
For the regular diagonal $R(t)=t$, every path has probability
$\binom{n_0+n_1}{n_0}^{-1}$, so this distance approaches **one** as
both class sizes grow. Integrating the conditional density in (12.8)
over its support and complement proves the formula.

Thus total-variation matching of the conditional **spacing pairs** is
the wrong route to the missing guarantee, even at the diagonal. This
does not contradict the centered, weak ROC-process convergence in §6:
it concerns a different object and a much stronger metric. Likewise,
an uncalibrated threshold on (12.7) would threshold a likelihood, not
a super-uniform $p$-value. It cannot be read as a confidence level.
The identity does not prove that the production bracket-and-trim band
undercovers; projection and trimming require their own analysis.

This distinction fits the auxiliary-set validity framework of
[Martin, *Random sets and exact confidence regions*](https://arxiv.org/abs/1302.2023):
propagating an auxiliary distribution and calibrating a confidence
procedure are separate steps. The identities above are proved directly
for this rank experiment, without invoking a general fiducial validity
theorem.

### 12.6 A computable honest band from a one-cut likelihood bound

The likelihood-ratio proposal becomes constructive with a bound that
removes all unknown within-bin shape. Fix a normalized predictive mass
$q(\lambda)$ on the finite set of label paths. It may depend on class
sizes, a prespecified model mixture, or independent training data.
A sequential predictor using only preceding labels and the remaining
class counts is also normalized. A full-path fitted numerator is not
automatically such a $q$.

Define the exact likelihood confidence set
$$
 \mathcal C_q(\lambda)
 =\{R:\mathscr L_R(\lambda)>\alpha q(\lambda)\}.            \tag{12.12}
$$
For every true $R$,
$$
 P_R\{R\notin\mathcal C_q(\Lambda)\}
 =\sum_{\lambda:\mathscr L_R(\lambda)\le\alpha q(\lambda)}
           \mathscr L_R(\lambda)
 \le\alpha\sum_\lambda q(\lambda)=\alpha.                 \tag{12.13}
$$
This is the elementary likelihood-ratio/e-value argument underlying
[Wasserman–Ramdas–Balakrishnan, *Universal inference*](https://arxiv.org/abs/1912.11436).
No sample split is needed when $q$ is fixed in advance. The test
statistic is $q/\mathscr L_R$ on paths of positive null probability.

**Proposition 12d (one-cut, all-completions bound). [Exact; derived here]**
Let $(i_k,j_k)$ be the prefix class counts after the first $k$ labels,
$k=0,\ldots,N$, where $N=n_0+n_1$. Write
$b_{n,i}(x)=\binom ni x^i(1-x)^{n-i}$, including endpoint limits.
Define
$$
 H_\lambda(t,r)=\sum_{k=0}^{N}
           b_{n_0,i_k}(t)b_{n_1,j_k}(r).                  \tag{12.14}
$$
Then, as deterministic inequalities for all $t$ and $R$,
$$
 0\le\mathscr L_R(\lambda)
       \le H_\lambda(t,R(t))\le1.                        \tag{12.15}
$$
This bounds the likelihood **uniformly over every CDF with $R(t)=r$**,
including jumps and unseen mass on either side of $t$.

*Proof.* At the fixed cut $t$, the counts
$I=\#\{U_i\le t\}$ and $J=\#\{W_j\le t\}$ are independent
Binomial$(n_0,t)$ and Binomial$(n_1,R(t))$. If the merged labels are
$\lambda$, the observations at or below the cut form a prefix, so
$(I,J)$ is one of its $N+1$ distinct vertices. The disjoint probabilities
of these vertex events sum to (12.14). Forgetting the order on either
side only enlarges the event. $\square$

**Corollary 12e (finite-sample honest outer band). [Exact]** For each $t$,
let
$$
 \begin{split}
 A_\lambda(t)&=\{r\in[0,1]:H_\lambda(t,r)>\alpha q(\lambda)\},\\
 L_q(t)&=\inf A_\lambda(t),\qquad U_q(t)=\sup A_\lambda(t).
 \end{split}                                             \tag{12.16}
$$
If this set is empty, report $[0,1]$ at that coordinate. Any measurable
outer enclosure of these edges satisfies
$$
 \boxed{\quad P_R\{L_q(t)\le R(t)\le U_q(t)\ \forall t\}
                      \ge1-\alpha.\quad}                \tag{12.17}
$$
Indeed, on the single event
$\mathscr L_R(\Lambda)>\alpha q(\Lambda)$, (12.15) places
$R(t)$ in $A_\Lambda(t)$ at **every** $t$. Equation (12.13) controls
the complement. Alternatively compute on a finite reporting grid
and use the monotone continuum extension in §1, optionally applying
the coverage-preserving shape tightening in §8. Set the terminal
edges at $t=1$ to one. No per-coordinate or candidate multiplicity
factor occurs.

This supplies a concrete outer projection over the unrestricted
monotone class. It requires neither a derivative nor a guessed gap
completion. Its guarantee comes from containing the likelihood set;
it can be substantially conservative. It is a different construction
from the production fiducial tube.

**Certified scalar computation.** Group (12.14) by $j$:
$$
 H_\lambda(t,r)=\sum_{j=0}^{n_1} c_j(t)b_{n_1,j}(r),\qquad
 c_j(t)=\sum_{k:j_k=j}b_{n_0,i_k}(t)\in[0,1].              \tag{12.18}
$$
These are Bernstein coefficients. On $[0,1]$ the polynomial lies
between their minimum and maximum: its basis is nonnegative and
sums to one. Midpoint de Casteljau subdivision gives the coefficients
on each half-interval by repeated adjacent averaging. Discard an
interval only if its **upper coefficient bound** is at most
$\alpha q(\lambda)$; otherwise retain it or subdivide. At a computation
limit, retain every unresolved interval and report their hull.
There is no assumption that $A_\lambda(t)$ is connected.
Exact rational arithmetic, or outward-rounded interval arithmetic
including the coefficients and cutoff, preserves the theorem.
Floating-point root finding alone does not certify it.

**An exact efficiency limitation.** The one-cut relaxation forgets
much of the rank path, and a weak $q$ imposes another loss. With
$n_0=n_1=n$, uniform $q$, the all-positive-before-negative path, and
$t=1/2$, the endpoint coefficient is $c_0=2^{-n}$ whereas the rejection
cutoff is $\alpha/\binom{2n}{n}$. For every $n\ge1$ and
$0<\alpha<1$, $c_0$ exceeds the cutoff. Thus this band retains $r=0$
even after complete sample separation at that FPR. It can be much
too wide. This argues for richer likelihood bounds and a better fixed
predictor, not for presenting the one-cut band as an M3 replacement.

### 12.7 Refining the likelihood bound without restricting the ROC class

**Proposition 12f (cell dynamic program and a uniform error bound).
[Exact; derived here]** Partition placement space into ordered cells
$[0,t_1],(t_1,t_2],\ldots,(t_{m-1},1]$ with negative probabilities
$a_h=t_h-t_{h-1}$ and positive probabilities
$b_h=R(t_h)-R(t_{h-1})$, using $R(t_0)=R(0-)=0$, $t_0=0$, and $t_m=1$.
Atoms belong to the cell containing their location; negatives hit
no boundary almost surely. Let $h_{\max}=\max_h a_h$.

Use the path's prefix counts $(i_k,j_k)$. Initialize
$D_0(0)=1,D_0(k)=0$ for $k>0$, and recurse
$$
 D_h(k)=\sum_{l=0}^{k}D_{h-1}(l)
   \frac{a_h^{i_k-i_l}b_h^{j_k-j_l}}
        {(i_k-i_l)!(j_k-j_l)!}.                          \tag{12.19}
$$
Then $\overline{\mathscr L}_{\mathcal T}=n_0!n_1!D_m(N)$ bounds
$\mathscr L_R(\lambda)$ from above. For a lower bound
$\underline{\mathscr L}_{\mathcal T}$, use the same recursion but
omit every transition with **both** class counts positive. They obey
$$
 \begin{split}
 0\le\underline{\mathscr L}_{\mathcal T}
 &\le\mathscr L_R(\lambda)
 \le\overline{\mathscr L}_{\mathcal T}\le1,\\
 \overline{\mathscr L}_{\mathcal T}
       -\underline{\mathscr L}_{\mathcal T}
 &\le n_0n_1\sum_h a_hb_h
 \le n_0n_1h_{\max}.
 \end{split}                                             \tag{12.20}
$$
Refining a partition decreases the upper bound and increases the lower
bound for the same fixed $R$. Their difference converges to zero
uniformly over all placement CDFs, at fixed class sizes.

*Proof.* The probability of both classes' cell counts is the product
of two multinomial probabilities. A compatible allocation cuts
$\lambda$ into $m$ consecutive blocks, allowing empty blocks.
Equation (12.19) sums the multinomial weights of every such allocation,
with common factor $n_0!n_1!$. The allocations are disjoint. The upper
bound ignores internal block ordering; a pure-class block already has
its ordering determined. The lower bound therefore sums allocations
on which the path is forced. The difference requires at least one
mixed cell. A negative–positive pair shares a cell with probability
$\sum_h a_hb_h$; a union bound over $n_0n_1$ pairs gives (12.20).
Any fine compatible allocation is coarsely compatible, and any coarse
pure allocation remains pure after refinement. These event inclusions
give the monotonicity. $\square$

The recurrence uses $O(mN^2)$ arithmetic operations and $O(N)$ working
memory. All terms are nonnegative. Larger class sizes require scaling
or log representations with controlled roundoff. The uniform error
bound is rough: relative accuracy at the likelihood cutoff can require
very fine partitions, especially for small $q(\lambda)$.

Two consequences make this useful for unrestricted outer inversion:

- **Uniform bounds on boxes of ROC values.** Suppose a search box gives
  $\ell_h\le R(t_h)\le u_h$. Then $b_h\le\bar b_h=u_h-\ell_{h-1}$,
  with the same boundary conventions. For a feasible box these caps
  are nonnegative. Substitute them for $b_h$ in (12.19) and cap the
  result at one. Nonnegative coefficients ensure that this bounds the
  likelihood of **every** monotone completion in the box, even though
  the substituted masses need not sum to one. Reject a box only when
  this bound is at most $\alpha q(\lambda)$, or when infeasibility is
  established. Start from the full ordered cube of knot values and
  retain every unresolved box. The fiducial cloud may guide subdivision
  without restricting that initial domain. Stopping then affects width,
  not coverage. Equation (12.20) applies to actual masses, not arbitrary
  mass caps in a wide box.
- **An exact finite model for checks.** If both classes have uniform
  conditional locations within each positive-length cell, a block
  with $a$ negatives and $b$ positives has each internal label order
  with probability $\binom{a+b}{a}^{-1}$. Replace the factorial
  denominator in (12.19) by $(a+b)!$ to obtain the exact rank likelihood
  of the corresponding piecewise-linear ROC. A separate zero-width
  cell with zero negative probability can represent a positive atom.
  This is a verification model; the bounding construction does not
  assume piecewise linearity of the truth.

**Verification and practical status.** The
exact-arithmetic script `experiments/rank_likelihood_checks_20260906.py`
and its results `experiments/res_rank_likelihood_checks_20260906.json`
(archived at git `8f904e6`)
check 2,358 exact anchor/path compatibility cases against independently
merged quantile draws, 210 path/model combinations, normalization of
25 complete rank laws, and 544 one-cut/subdivision identities. They verify the known
diagonal and single-atom laws, likelihood containment, refinement
monotonicity, the mixed-cell bound, equivalence of the two-cell recurrence
and (12.14), and the selected-error inclusion used in (12.17).
The models include both imbalance directions, an empty interior cell,
an interior atom, and endpoint atoms. All exclusion decisions use
rational arithmetic.

The 32 enumerated grid-coverage cases use uniform $q$, class sizes
1/3, 3/1, 2/2, and 3/3, and $\alpha=.05,.5$. Errors range from zero
to .011231, and mean grid widths from .926977 to .998449.
A jump at $15/16$ produces positive-probability rejection events,
checking the error inclusion beyond cases with no misses.
The widths and error rates show severe conservatism, not useful calibration.
The widths are averages over 17 grid coordinates, **not** integrated
continuum widths; the experiment leaves the raw terminal enclosure
untightened. For one nonuniform five-label example, refinement from
2 to 128 cells shrinks the likelihood bracket from $[0,.2783203]$ to
$[.0422212,.0469193]$, enclosing the exact value $.04453125$.

These results advance the computational existence question: a
finite-sample honest construction is specified, with an outer
approximation that can stop safely. They do **not** establish useful
width, near-nominal coverage, or a guarantee for the production trim.
The efficiency questions are now the predictive likelihood penalty,
information lost by cell coarsening, and the cost of sufficiently
tight certified bounds.

## 13. The strongest next theory and experiment targets

### 13.1 Missing theory, ranked by importance

The fundamental gap is the connection between the conditional fiducial
cloud and repeated-sampling coverage, not the Dirichlet spacing law itself.
Section 12.5 now identifies the conditional law exactly; strong
conditional spacing matching is ruled out even at the diagonal.
Sections 12.6–12.7 supply an honest alternative with computable outer
bounds, but leave its efficiency unresolved. The priorities below
distinguish those results from a guarantee for the existing trim.

1. **Full-bracket coverage at adaptive depth.** The [path-tail analysis](path_tail.md) handles the infinite-cloud fixed-level version.
   Full bracketing removes the arbitrary within-gap completion, with
   controlled area cost (§3.1). It does not resolve calibration: conditional
   on the merged ranks, the true spacing pair does not have the law of
   independent auxiliary Dirichlet draws. Retaining 95% of the bracketed
   cloud therefore does not establish 95% population coverage.
   [Section 6.2a](#62a-when-the-trim-cannot-keep-up-with-the-output-grid)
   rules out bounded draw or trim budgets in the smooth native-grid
   limit and gives a sufficient cap under a separate raw calibration.
   The open question is whether growing both budgets can yield useful
   full-curve coverage with the adaptive trim alone.
   Equations (12.7)–(12.11) identify the compatibility event and its
   conditional likelihood tilt; they give a concrete object to analyze
   rather than assuming conditional Dirichlet exactness.
2. **Joint control of protected tails and the remaining interior.**
   Exact boundary localization (§10) is not a bound on failures outside
   the floor. A sufficient missing result is
   $P_R\{V(B_F;A^c)\}\le\alpha_I$ uniformly over a stated class, with
   $\alpha_M+\alpha_I\le\alpha$. A tighter joint analysis could avoid
   spending the full M3 error cap in a union bound when its failures and
   exterior failures overlap or are otherwise constrained. This would
   make cut-point optimization a coverage–width problem with a justified
   risk constraint. Moving-boundary asymptotics may supply a
   class-restricted route; they cannot silently cover arbitrary jumps
   or unseen interior slivers.
3. **An efficiency benchmark beyond perfect separation.**
   The lower bound in §9 does not describe necessary width across ordinary
   ROC shapes, imbalance, and alpha. We need local or minimax width
   benchmarks under explicit objectives, together with a quantitative
   account of M3's projection conservatism. The central opportunity is
   a finite-sample honest construction that retains the direct ROC's
   quadratic combination of the two sampling errors (§11.1), rather
   than paying for two separately protected CDFs. The Gaussian geometry
   alone does not prove such an efficiency result. The one-cut inversion
   in §12.6 is an exact but inefficient baseline: its separation example
   proves that validity alone does not preserve the desired geometry.
   Quantifying the gains from cell refinement and an improved fixed
   predictor is now a bounded next project.
   [Path-tail §9.6](path_tail.md#96-a-lower-bound-on-expected-band-area)
   gives a finite-panel expected-area benchmark for rank-based interval
   bands. It uses §12.7's exact polygon likelihood, a specified reference
   law and randomized decisions. Tightness for the larger class and the
   area gap for M3 remain open.
4. **Honest adaptation and error allocation.**
   A router needs control of the selected fiducial failures in (12.3),
   not just marginal coverage estimates within AUC/sample-size cells.
   Directional and regional balancing likewise need joint calibration.
   The Gaussian sign result is an interior benchmark, not a finite-sample
   account of how completion, trimming, and floors redistribute errors.
   A finer router wedge and optimized regional levels should follow
   better risk control, not substitute for it.
5. **A complete theorem for the computational procedure.**
   The regular-interior argument still needs formal conditional
   completion and quantile/depth convergence. A theorem for production
   additionally needs explicit errors for finite Monte Carlo budgets
   and thinned trimming grids, or an implementation regime satisfying
   the asymptotic assumptions (§6.2). This is likely the most tractable
   proof-completion project, but it would not settle unrestricted
   full-curve coverage.

6. **The interior surplus as a design quantity.** Section 6.6 proposes a
   smoothing explanation for the raw tube's interior over-coverage and a
   depth rule with promising measured calibration on a few cells.
   Three things are missing. First, a proof of (6.7)–(6.9) with explicit
   bias and remainder control, and a derivation of the proposed $n^{-1/4}$
   cutoff shift and its coefficient. Second,
   the behaviour of the smooth-truth depth under imbalance, at small $n$
   where $h_t$ spans a large share of the grid, and at $n_0\ge5{,}000$.
   Third, and decisive for the hybrid: reducing interior conservatism could
   expose failures from the unbounded exterior term. That exchange should
   be measured on the red-team cells before the rule is adopted anywhere.

**Research judgment.** Resolve full-bracket calibration first, then
joint tail/interior risk; postpone fine-tuning the router wedge.
Finishing the interior theorem offers a comparatively tractable formal
result. Direct rank-test inversion has the largest potential payoff for
uniform honesty because it can replace the missing fiducial coverage
justification. Certified outer likelihood inversion is now available
in §§12.6–12.7; obtaining useful width and efficient Monte Carlo test
inversion remain open.

### 13.2 Concrete proof and experiment targets

**When does thinning start to matter?** [Section 6.2a](#62a-when-the-trim-cannot-keep-up-with-the-output-grid)
settles the strict native-grid limit under its assumptions when
either budget stays bounded. The practical question is when a change
in computation buys appreciable protection. A useful pilot would pair the diagonal
with a smooth increasing ROC at sizes on both sides of the production
thinning threshold. The sparse [router checks](../data/results/auto_rule/validation_plan.md)
could serve as a separate stress panel. Crossing the default and a larger
draw count $M$ with the default and a denser set of trim columns $B$
helps identify which budget limits coverage. An all-column arm is useful
where affordable. Sharing labels and nested clouds while holding the output
grid and trim fraction fixed should make small differences easier to see
for both the fiducial and tightened hybrid procedures.

Record actual $M,B$, selected depth, strict whole-grid and regular
interior coverage, miss location and magnitude, step area and cost.
Report paired effects of increasing each budget alone and both together.
Keep the legacy tolerance separate. A recovery over the tested range
cannot establish that growing both budgets suffices asymptotically.

The remaining experiments address distinct questions.

1. **Full-bracket fiducial variant with frozen trimming.** Keep the
   production cloud and trim index, then use bracket edges instead of
   one completion. Equations (3.3)–(3.5) prove containment and quantify
   area cost. Compare against $C=1$, the frontier hybrid, and M3 on
   prospective slivers, hooked curves, jumps, ties, and imbalance.
   Can it remove lower-edge failures without M3's full projection cost?
   Measure the finite-sample trade-off. At the same depths the full
   brackets share the bounded-budget obstruction in §6.2a.
2. **Exact-cut hybrid as a secondary ablation.** Compare (10.1) and
   (10.7), with prespecified budgets, against the empirical frontier.
   Separate coverage gained inside the new margin from failures left
   in the interior. Record post-closure area and both directional events.
   Stage F suggests the residual interior may now be the binding problem.
3. **Finish a publishable interior theorem.** Formalize conditional
   completion negligibility, uniform quantile/depth convergence, and
   the Gaussian sign result. Explicitly use increasing trim resolution
   and $M$. Establish a moving-boundary extension only under stated,
   uniform regularity conditions; it would supply the missing link in
   (10.11), not a guarantee for arbitrary discontinuous curves.
4. **Make certified rank inversion informative.** Implement the cell
   upper bound (12.19) on boxes of ordered ROC values, retaining every
   unresolved box. Compare fixed predictive mixtures against uniform
   $q$, and measure the likelihood penalty separately from cell and
   coordinate-projection slack. The one-cut result is a conservative
   baseline with a proved width defect, not the target method. Begin
   with enumerable small experiments, then compare width with M3.
   Keep all between-grid allocations and use the monotone continuum
   extension. Fiducial geometry may prioritize subdivisions, never
   restrict the domain. Efficient inversion of calibrated Monte Carlo
   rank tests remains a separate, potentially sharper route.
5. **Smooth-truth depth as a paired arm.** On the complement of the floor
   region, compute the depth from kernel-smoothed standardized draws (§6.6)
   on the same cloud as the default hybrid. Report interior and whole-band
   coverage at $\alpha=.5,.2,.05$, the region-boundary flips, and the
   red-team cells. The prediction on file is interior miss at nominal and
   8–17% less width at 500/500.
6. **Optimize error placement only after controlling risk.** Separate
   lower/upper and regional constraints, using (6.5) as an interior
   benchmark. Retune for multiple alpha values, including .5.
   A width reduction at alpha .05 is not evidence that M3's high-alpha
   projection conservatism has been solved.

For every candidate, report simultaneous coverage, the two directional
failure probabilities (allowing overlap), regional any-failure rates,
conditional-on-miss magnitude, integrated width, and paired WH/KS/M3
ratios. An unconditional 95th percentile of violation magnitude can
equal zero simply because coverage exceeds 95%; it is not evidence that
the remaining misses are small.

The central unresolved efficiency question is precise: **can we preserve
direct ROC error cancellation while protecting unobserved probability
allocations, at useful computational cost and width?**
The likelihood construction supplies finite-sample protection without
two marginal-CDF rectangles, but the one-cut example shows that this
alone is insufficient. The bracket-area result makes narrower
completion protection credible; the missing-mass result states the
protection that cannot be removed.

## 14. Sources and the boundary of the claims

- The sampling ROC limit and its two-class variance decomposition are
  classical; see
  [Hsieh–Turnbull (1996), ROC estimation](https://doi.org/10.1214/aos/1033066197).
  Section 6 gives the derivative needed for this construction.
- [Praestgaard–Wellner (1993)](https://sites.stat.washington.edu/jaw/JAW-papers/jaw-praest-93AP.pdf)
  supplies the weighted empirical-process theorem used in §6.
  Theorem conditions and conclusions on pp. 2056–2057 were checked
  directly; the proof here uses normalized exponential weights.
- [Cui–Hannig, generalized fiducial survival inference](https://arxiv.org/abs/1707.05034)
  provides the related fiducial framework and a functional
  Bernstein–von Mises theorem. It does not prove finite-sample coverage
  of this two-class ROC completion and trim.
- [Myllymäki et al., global envelope tests](https://arxiv.org/abs/1307.0239)
  provides the exchangeable Monte Carlo envelope-test framework.
  Its exactness depends on exchangeability with the observation.
- [Pitt (1982)](https://doi.org/10.1214/aop/1176993872)
  supplies Gaussian association for nonnegative covariances;
  §6.3 derives the ROC directional bound from it.
- [Martin, *Random sets and exact confidence regions*](https://arxiv.org/abs/1302.2023)
  provides related auxiliary-set validity theory. Section 12.5 proves
  its rank-specific identities directly.
- [Wasserman–Ramdas–Balakrishnan, *Universal inference*](https://arxiv.org/abs/1912.11436)
  supplies the likelihood-ratio validity principle behind (12.13).
  The bracket identity, path-prefix relaxation, and cell bounds are
  derived here; that paper does not establish their efficiency.
- Esary, Proschan and Walkup (1967), *Association of random variables, with
  applications*, Ann. Math. Statist. 38, supplies association of
  nondecreasing functions of independent variables, used in Proposition 12i.
- Empirical claims come from the
  boundary follow-up and Stage F studies as consolidated in the
  [research record](research_record.md), and their archived results,
  not from these literature theorems.

The gap-area, coverage-algebra, boundary-inversion, missing-mass,
bracket–likelihood, and cell-bounding arguments are derived in this
document. “Derived here” identifies the proof's location, not a claim
of priority over all existing literature.
