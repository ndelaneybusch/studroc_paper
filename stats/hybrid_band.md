# Fiducial Simultaneous Confidence Bands with a Localized ELL Floor

## Abstract

The hybrid keeps the narrow interior of a rank-space fiducial ROC
band and uses an equal-local-levels (ELL) floor where interpolation
near the endpoints is most vulnerable. In the [seven-family study](#37-simulation-evidence),
the nominal 95% hybrid averaged **98.0–98.2% coverage at 59–68% of KS
area** across three prevalence settings. No cell was significantly
below nominal at any tested level. These results use interior knots,
a $10^{-6}$ TPR tolerance and trapezoidal area. They support the hybrid
as a practical choice when width matters and the application resembles
the populations studied.

For a distribution-free finite-sample guarantee, use
[standalone ELL](ell_band.md#31-coverage-guarantees). The hybrid
applies ELL to a left prefix and an expanded right saturated run.
It fixes these regions, recalibrates the trim on the remaining
columns using the same cloud, then tightens the regional hull to
a monotone band. Tightening preserves simultaneous coverage and
leaves the recalibrated fiducial edges unchanged outside the regions.
The whole-curve miss probability is bounded by the ELL level plus
the probability of a fiducial miss outside them.

The [continuous ramp](#a-continuous-ramp-at-auc-90) in §3.4 shows
why that last term matters. At one exposed knot the band often
misses by only a few hundred-thousandths of a TPR unit. The example
limits what can be guaranteed across all populations. The frequency
and consequences of such errors in an application depend on the
score distributions and operating points of interest.

This document specifies the production hybrid, called `fiducial_hybrid` in the simulation suite and enabled by `m3_floor=True` or `M3Floor()` in the fiducial API. Its components are specified in [`fiducial_band.md`](fiducial_band.md) and [`ell_band.md`](ell_band.md); the code calls ELL `m3`. We use those specifications for cloud generation, rank depth, corner allowances, and ELL calibration rather than repeating them. [`fiducial_band_theory.md`](fiducial_band_theory.md), especially §§8 and 10, is cited below as “theory.”

---

## 1. Setup and Assumptions

Use the data, sampling assumptions, score direction, and population ROC estimand of [`fiducial_band.md` §1](fiducial_band.md#1-setup-and-assumptions). In particular, the two samples are independent, their sizes $`n_0,n_1\ge1`$ are fixed or conditioned on, and the scoring rule is independent of the evaluation sample. The target is simultaneous coverage of the **true population** ROC $`R`$, including its endpoints. The probability includes the fiducial Monte Carlo randomization and any randomized tie-breaking.

No common support, density, or smoothness assumption is needed for the deterministic containment results or for the ELL component's guarantee. Smoothness would be needed for an exterior approximation theorem; no such theorem for the default hybrid is established here. Ties use the randomized ROC estimand and shared tie resolution described in the component documents. The deterministic `tie_break="even"` option does not inherit the randomized-tie theorem.

**Notation.** Let $`\mathcal T=\{t_k=k/n_0:k=0,\ldots,n_0\}`$ be the native grid, $`\mathcal J`$ the production trim indices, $`M`$ the cloud size, and $`a=1-(1-\alpha)^C`$ the fiducial trim level. The default is $`C=1`$, so $`a=\alpha`$. We identify a region $`A`$ with its native-grid index mask. Write $`B_F=[L_F,U_F]`$ for the fiducial **parent actually used in the hull**, after its corner allowances. With default recalibration this is not the unfloored band computed on $`\mathcal J`$. Write $`B_M=[L_M,U_M]`$ for the ELL band at level $`\alpha_M`$.

**Defaults.** The fiducial API itself defaults to `m3_floor=False`. Once enabled, `M3Floor()` selects:

| Setting | Default | Meaning |
|---|---|---|
| `rule` | `"exact"` | Binomial-tail left criterion and binomial-inversion right margin |
| `eps` | $`10^{-3}`$ | Threshold in the left-cut numerical criterion |
| `delta` | $`0.025`$ | One-sided right-boundary error budget |
| `alpha` | `None` | Use the requested band level as $`\alpha_M`$ |
| `split_ratio` | `"sample_size"` | ELL class allocation from the class sizes |
| `closure` | `"tighten"` | Forward maximum of the lower hull; reverse minimum of the upper hull |
| `recalibrate_trim` | `True` | Recompute depth on $`\mathcal J\setminus A`$ |

These are separate controls, not a decomposition of $`\alpha`$ into a proved total error budget. In particular, the name `"exact"` refers to the laws used in the region rule; it does not certify the adaptive left cut or the hybrid's full-curve coverage.

---

## 2. Algorithm

### 2.1 Shared Rank Reduction and Cloud

Resolve ties once and form the descending-score label sequence $`\lambda`$. Compute the empirical positive counts $`\hat k_k`$ as in [`fiducial_band.md` §2.1](fiducial_band.md#21-merged-label-sequence-and-empirical-roc), including the sentinel $`\hat k_{n_0}=n_1`$. Generate one fiducial cloud and its inclusive pointwise ranks by §§2.3–2.4 of that document.

Compute the original trim depth $`j_0=j(\mathcal J,a)`$ using its §2.5. Here “original” means the production trim grid: all columns when $`n_0+1\le2001`$, otherwise the thinned grid returned by `production_trim_rows`. It does not mean every native column at large sample sizes. The tube is always evaluated at every native column.

### 2.2 Left Prefix

For a fixed native index $`k`$, the probability that one cloud draw's first negative anchor exceeds $`t_k`$ is

```math
p_k=(1-k/n_0)^{n_0},\qquad p_{n_0}=0.
```

The exact rule selects the smallest index satisfying the numerical binomial-tail criterion

```math
k_L=\min\left\{k\in\{0,\ldots,n_0\}:
  P\{\operatorname{Binomial}(M,p_k)\ge j_0\}\le\epsilon\right\}.
```

The **cutoff itself is included**: the left mask is $`k\le k_L`$. The implementation computes $`p_k`$ with `exp(n0 * log1p(-k / n0))` and the tail with `binom.sf(j0 - 1, M, p_k)`, scanning upward from zero. The criterion always terminates because $`p_{n_0}=0`$.

For fixed $`k`$, the count of end gaps reaching $`t_k`$ is binomial conditional on the labels. However, $`j_0`$ and hence $`k_L`$ are selected from the same cloud. The plug-in criterion is not an exact conditional or unconditional probability statement about the selected cutoff. Nor does an end-gap count alone determine which draws supply the lower order statistic. It must not be implemented or interpreted as “the lower edge is a chord with probability at most $`\epsilon`$.” Theory §10.6, Corollary 10d gives the valid monotonicity statement for this criterion.

### 2.3 Right Saturated Run

Find the first saturated empirical column and the run length:

```math
k_{\mathrm{sat}}=\min\{k:\hat k_k=n_1\},\qquad K=n_0-k_{\mathrm{sat}}.
```

Thus $`K`$ counts negatives below the smallest positive in the shared label sequence. It is not the number of saturated grid columns, which includes the terminal sentinel.

The exact rule uses

```math
s_U(K;\delta)=
\begin{cases}
\operatorname{Beta}^{-1}_{1-\delta}(K+1,n_0-K),&K<n_0,\\
1,&K=n_0,
\end{cases}
\qquad
k_R=\max\{0,n_0-\lceil n_0s_U(K;\delta)\rceil\}.
```

The right mask is $`k\ge k_R`$, including its start. In floating-point code the expanded length is `ceil(n0 * s_upper - 1e-9)`; the subtraction is a rank-scale rounding tolerance, not an additional statistical allowance. When $`K=n_0`$, the code returns $`k_R=0`$ directly. When $`K=0`$, the Beta bound still gives a nonzero margin.

For continuous scores, conditional on the positive sample, $`K\sim\operatorname{Binomial}(n_0,S)`$ with $`S=F(Y_{\min})`$. For a prespecified $`\delta`$, binomial inversion gives $`P(S>s_U)\le\delta`$. Ideal outward rounding therefore encloses the true terminal interval $`[1-S,1]`$ with probability at least $`1-\delta`$. Theory Proposition 10a gives a separate auxiliary-coordinate interpretation valid for every within-gap completion. Neither result controls the fiducial band outside the selected region. The numerical implementation inherits the usual Beta-quantile and rounding qualifications of the component algorithms.

### 2.4 Region and Comparison Rule

Freeze the native-grid mask

```math
A=\{k:k\le k_L\}\cup\{k:k\ge k_R\}.
```

The two pieces may overlap or meet with no intervening grid point; in that case every column is floored. Do not rebuild the mask after recalibration.

The alternative `rule="stage_f"` uses

```math
k_L=\min\{n_0,\lceil\log(M+1)\rceil\},\qquad
k_R=\max\{0,n_0-K-\lceil2\sqrt{\max(K,1)}\rceil\}.
```

The $`\max(K,1)`$ is part of the implementation: at $`K=0`$ its right margin is two ranks. This rule ignores `eps` and `delta` in computing the mask, although `M3Floor` still validates them. Selecting `"stage_f"` changes only the cut rule; it does not automatically restore the historical split, closure, or trim policy. To reproduce the frozen Stage F combination, also set `split_ratio=0.5`, `closure="widen"`, and `recalibrate_trim=False`, with the study's draw budget.

### 2.5 Complement Trimming

If recalibration is enabled, let $`\mathcal J'=\mathcal J\setminus A`$. When $`\mathcal J'`$ is nonempty, compute $`j_*=j(\mathcal J',a)`$ on the **same cloud**, with the same inclusive ranks, draw count, and effective level. If recalibration is disabled or $`\mathcal J'`$ is empty, use $`j_*=j_0`$. This is a fallback to the original depth, not a median-depth convention and not an instruction to return ELL alone.

Removing trim columns can only increase each draw's minimum rank depth, so $`j_*\ge j_0`$ (theory Proposition 10b). The complement must filter the existing production trim indices. Constructing a new thinning schedule on the complement would change the algorithm and could invalidate this nesting argument.

Build the pointwise order-statistic tube at $`j_*`$ on **all** native columns. Apply the fiducial corner allowances using $`\ell_*=j_*/(M+1)`$, as in [`fiducial_band.md` §§2.6–2.8](fiducial_band.md#26-order-statistic-tube). The allowance must be recomputed at the selected depth. Denote the resulting monotone band by $`B_F`$.

### 2.6 ELL Component and Regional Hull

Use $`\alpha_M=\alpha`$ when `floor.alpha is None`, otherwise the supplied `floor.alpha`. Build the ELL band directly from the **same tie-resolved labels**, using [`ell_band.md` §§2.3–2.7](ell_band.md#23-one-sample-ell-bounds) and the configured class split. The default is

```math
\rho=\frac{n_0^{-1/2}}{n_0^{-1/2}+n_1^{-1/2}}.
```

The ELL level and allocation must be specified without inspecting the ranks or cloud; the sample-size allocation is allowed because it depends only on the fixed class sizes. The hybrid does not enable `assume_r0_zero`, so the ELL upper edge at FPR zero remains unpinned.

Take the hull on $`A`$:

```math
\widetilde L_k=
\begin{cases}\min(L_{F,k},L_{M,k}),&k\in A,\\L_{F,k},&k\notin A,\end{cases}
\qquad
\widetilde U_k=
\begin{cases}\max(U_{F,k},U_{M,k}),&k\in A,\\U_{F,k},&k\notin A.\end{cases}
```

“Floor” means a lower limit on the band's room: it lowers the lower edge and raises the upper edge before closure. It is not replacement by ELL, intersection with ELL, or flooring only the lower edge.

### 2.7 Monotone Closure

The default `closure="tighten"` returns

```math
L_{T,k}=\max_{i\le k}\widetilde L_i,\qquad
U_{T,k}=\min_{i\ge k}\widetilde U_i.
```

The comparison `closure="widen"` returns

```math
L_{W,k}=\min_{i\ge k}\widetilde L_i,\qquad
U_{W,k}=\max_{i\le k}\widetilde U_i.
```

Both edges are clipped to $`[0,1]`$. Tightening requires monotone fiducial parent edges; `stitch_m3_floor` rejects a downward difference below $`-10^{-9}`$. The parent construction supplies monotone edges, so tightening yields a nonempty band. Both closures preserve $`L(0)=0`$ and $`U(1)=1`$. Do not pin $`U(0)`$ or $`L(1)`$ after closure.

### 2.8 Output Grid and Ties

Close the band on the native grid **before** any output resampling. Return `(fpr_grid, lower, upper)` with the conservative lower-left/upper-right step convention of [`fiducial_band.md` §2.2](fiducial_band.md#22-evaluation-grid). For an output point $`t`$, gather the lower edge at $`\lfloor tn_0\rfloor`$ and the upper edge at $`\min(\lceil tn_0\rceil,n_0)`$. Linear interpolation is not the coverage-preserving extension.

Tie-breaking is shared by the cloud, empirical counts, region, and ELL composition. Calling the public ELL routine independently on tied scores could select different labels and would not reproduce this algorithm. `fiducial_band_suite_rs` returns floor masks on the **native grid even when the returned band grid is resampled**; a mask cannot be indexed against a different grid without an explicit mapping.

---

## 3. Properties

### 3.1 Coverage Guarantees

Let $`V(B;D)`$ mean a strict miss at some native-grid index in $`D`$, and $`q_R(B)=P_R\{V(B;\mathcal T)\}`$. For a monotone truth, coverage on the native grid is equivalent to coverage of its conservative continuum extension. The following statements concern that extension, not a linearly interpolated plot.

**Proposition 1 (Whole-band coverage transfer).** *[Exact; theory §8 and Proposition 10e.]* Assume $`B_M`$ has its stated full-curve guarantee at the prespecified level $`\alpha_M`$. For either closure, any data- or cloud-selected region $`A`$, and the monotone parent $`B_F`$ actually used,

```math
q_R(B_H)\le\min\left\{q_R(B_F),\;
\alpha_M+P_R\{V(B_F;A^c)\}\right\}.
```

*Proof.* The unclosed hull contains $`B_F`$ everywhere. If ELL covers globally and $`B_F`$ covers on $`A^c`$, the hull covers globally. Widening preserves this event. Tightening covers a monotone truth exactly when the hull does (Proposition 2 below). The two event inclusions and a union bound prove the result. No independence between the region, cloud, and bands is needed. $`\square`$

The default's exterior term concerns the **recalibrated parent**, not the original raw band. Neither $`\epsilon`$ nor $`\delta`$ bounds it. Setting $`\alpha_M=\alpha/2`$ and trimming at $`\alpha/2`$ does not produce an honest $`1-\alpha`$ hybrid without a separate exterior theorem. ELL calibration and its numerical qualifications are those of [`ell_band.md`](ell_band.md).

**Regional coverage depends on closure.** The unclosed hull and widened band contain ELL on $`A`$, so their in-region miss probability is at most $`\alpha_M`$. For either direction separately, the sharper ELL bound is $`1-\sqrt{1-\alpha_M}`$ (theory Proposition 12i). These regional claims do **not** generally hold after tightening: an exterior lower edge can raise the lower edge inside the right region, and an exterior upper edge can lower it inside the left region.

For example, take five grid columns, $`A=\{0,3,4\}`$, parent edges $`L_F=(0,.2,.6,.6,1)`$, $`U_F=(.8,.9,.95,1,1)`$, and a hull partner $`B_M=[0,1]`$ everywhere. The monotone truth $`R=(0,.2,.4,.5,1)`$ lies in $`B_M`$ globally. Tightening returns $`L_T=(0,.2,.6,.6,.6)`$, which misses at index 3 **inside** $`A`$. The unclosed hull already missed at exterior index 2; tightening has moved that failure into the region without changing simultaneous coverage. This is a deterministic counterexample to a general regional-containment argument, not a measured frequency claim about ELL.

Directionally, Proposition 1 still holds for either closure with $`q_R(B_F)`$ and the exterior probability replaced by their corresponding one-sided versions and $`\alpha_M`$ replaced by $`1-\sqrt{1-\alpha_M}`$. Tightening preserves each global one-sided coverage event. An ELL-only regional cap can be recovered on the joint event that the corresponding parent exterior miss is absent; that is not a conditional calibration claim.

### 3.2 Closure and Exterior Identity

**Proposition 2 (Tightening preserves simultaneous coverage and leaves the exterior unchanged).** *[Exact; theory Proposition 10e, with the exterior identity derived here.]* For a monotone parent and any region,

```math
B_F\subseteq B_T\subseteq\widetilde B\subseteq B_W,
\qquad B_T(t_k)=B_F(t_k)\quad(k\notin A).
```

Moreover, $`B_T`$ and $`\widetilde B`$ cover exactly the same monotone truths on the grid.

*Proof.* Since $`\widetilde L_i\le L_{F,i}\le L_{F,k}`$ for $`i\le k`$, $`L_{T,k}\le L_{F,k}`$. The upper-edge argument is symmetric, proving parent containment. Tightening lies inside the hull by construction, and widening contains it. At an exterior column the hull equals the parent, forcing equality there. Finally, if a monotone $`R`$ covers every hull lower edge, then $`\widetilde L_i\le R_i\le R_k`$ for $`i\le k`$, so $`L_{T,k}\le R_k`$; the upper argument is symmetric. The converse follows from containment. $`\square`$

Consequently, the default hybrid's exterior miss event is **exactly** its recalibrated parent's exterior miss event on the native grid. Tightening does not add room there. Widening can add room outside $`A`$ and can cover truths that the hull misses. The precise coverage difference is

```math
q_R(B_T)-q_R(B_W)
=P_R\{B_W\text{ covers},\ \widetilde B\text{ misses}\}\ge0.
```

This identity measures a tradeoff; it does not bound its size. Equality of the default band and parent outside the mask need not carry over to a coarser resampling whose adjacent native indices straddle the mask.

### 3.3 Recalibration and Nesting

**Proposition 3 (Same-cloud recalibration narrows the complete hybrid).** *[Exact; theory Proposition 10b and Corollary 10c, extended to either closure.]* Hold the cloud, level, empirical counts, floor mask selected from $`j_0`$, ELL band, and closure fixed. Then

```math
j_*\ge j_0,\qquad
B_{H,\mathrm{recal}}\subseteq B_{H,\mathrm{original}}.
```

*Proof.* Restricting the trim domain increases each draw's minimum depth and hence cannot decrease its selected order statistic. A larger trim depth raises the lower tube edge and lowers the upper tube edge at every column. The CP-form upper allowance also decreases as $`j/(M+1)`$ increases; the fixed zero-lower prefix and monotone repair preserve nesting. Hulls with the same ELL band and both kinds of cumulative closure preserve these edge orderings. The empty-complement fallback gives equality. $`\square`$

Recalibration therefore cannot improve coverage relative to its otherwise identical original-depth hybrid on a coupled realization. It can still repair misses of the original **unfloored** band, since adding ELL and recalibrating act in opposite directions. There is no general containment between the default hybrid and the unfloored band.

For a fixed parent and region, decreasing $`\alpha_M`$ widens the ELL component and hence the hybrid under either closure, subject to the component's numerical calibration. Enlarging the region also widens a fixed-parent hull. Under default recalibration, changing region budgets changes the parent too, so the latter fact does not imply monotonicity of the complete procedure in `eps` or `delta`. Shared-cloud nesting across requested $`\alpha`$ levels is likewise not established for this adaptive hybrid.

### 3.4 Full-Grid Floors and Remaining Theory

If $`A=\mathcal T`$, the complement is empty and the algorithm takes the full pointwise hull of the original fiducial band and ELL. Both parent bands are monotone, so the hull already is monotone and either closure leaves it unchanged. It contains ELL everywhere; it equals ELL only if ELL contains the fiducial band. Perfect separation gives $`K=n_0`$ and therefore this case under either cut rule. This removes the forced separated-path failures used in [`fiducial_band.md` Proposition 2](fiducial_band.md#31-coverage-guarantees) whenever ELL covers; it does not establish conditional $`1-\alpha_M`$ coverage given separation.

More generally,

```math
P_R\{V(B_H;\mathcal T),\ A=\mathcal T\}\le\alpha_M.
```

If the floor is the full grid for every realization, the hybrid has global coverage at least $`1-\alpha_M`$. For a random full-grid event, the displayed joint bound does not imply the same conditional bound after selecting that event.

The interior theorem for the fiducial band cannot simply be applied to $`\mathcal J\setminus A`$. That domain is random, its cuts move toward boundaries in some sampling regimes, and the production trim grid is thinned. A fixed regular-interior approximation does not control this exterior domain uniformly. Theory §10.4 identifies a sufficient extension: an event $`E`$ enclosing the relevant endpoint-completion regions with $`P(E^c)\le\delta_{\mathrm{cut}}`$, together with

```math
P_R\{V(B_F;A^c)\cap E\}\le\alpha_I
\quad\Longrightarrow\quad
q_R(B_H)\le\alpha_M+\delta_{\mathrm{cut}}+\alpha_I.
```

**Exterior obstruction for the default hybrid.** Write $n=n_0,m=n_1$.
Use the [step experiment](fiducial_band_theory.md) with a fraction $w$
of positives in the gap and the remaining $1-w$ strictly below both
negative blocks, $0<w<1$. All component distributions are continuous.
The truth is zero before $q$, then $w$ until the terminal jump to one.
The AUC is $w(1-q)$, which can be arbitrarily close to one.

Put $k=\lceil nq\rceil-1$. For the exact cut rules assume
$$
 1\le k<n,\quad M e^{-(k-1)}\le\epsilon,\qquad
 k<n-\lceil n(1-\delta^{1/n})\rceil .
$$
Then in exact arithmetic the whole-curve coverage satisfies
$$
 P(\text{cover})\le
 1-[1-w^m-(1-w)^m]P\{\operatorname{Bin}(n,q)\le k\}.
$$

Indeed, when both positive blocks occur, $K=0$, so the second cut
inequality excludes $k$ from the right mask. At index $k-1$ the
left criterion is at most the probability of one or more successes,
bounded by $M e^{-(k-1)}$ regardless of the selected depth. Thus $k$
is exterior. If at most $k$ negatives occupy the high block then
$\hat k_k>0$, so the lower allowance is inactive. Every draw is
strictly positive there. Recalibration preserves the failure and
tightening cannot lower this edge. Independence gives the product.

For example $n=100,m=60,q=w=.5,M=20{,}000$ with default cuts
gives coverage at most .539795. The [path-tail calculation](path_tail.md)
treats this same family and shows which three checks replace the
forced miss.

For fixed $q,w,\epsilon,\delta$ and $\log M=o(n)$ both cut conditions
eventually hold. As both classes grow, the binomial CLT gives
$\limsup P(\text{cover})\le1/2$. This rules out unrestricted nominal
coverage above one half even with an arbitrarily conservative floor.
The argument requires strict coverage and tightening. Widening closure
can change the exterior. A second interior jump also works by inserting
a third negative block below the low positives and leaving nonzero
negative-class mass between the jumps. Then $k_R/n$ converges to the
second jump by binomial consistency, so the same limit follows.

#### A continuous ramp at AUC .90

A high AUC says little about where the ROC first leaves zero. Take
negative scores $X\sim U[0,1]$ and positive scores $Y=1-W$ with
$W\sim U[.0501,.1499]$. The ROC is the CDF of $W$, a straight ramp
between two plateaus. Its slope changes direction once and
$\mathrm{AUC}=1-EW=.90$. At FPR .05 the true TPR is still zero.
A single positive among the scores above the 26th negative can make
the lower edge strictly positive there.

**Frequency and size of the error.** With 500 observations per class,
20,000 draws and the default tightened hybrid, strict simultaneous
coverage on this population is **below 49.34%** at any requested level.
In 128 simulations at nominal 95%, 58 bands covered (45.3%, exact
binomial 95% interval 36.5–54.3%). The strict native-grid check and
the [main suite's scoring rule](#37-simulation-evidence) gave the same count.

At FPR .05 the lower edge missed in 68 datasets. Among these the median
excess was .000020 TPR, the 90th percentile .000120 and the maximum
.02377. All three count equally against simultaneous coverage. Their
practical effects can differ greatly at a chosen operating point.
The ramp isolates a weakness of the mask. The seven-family study in
§3.7 addresses performance across a broader range of applications.

**Proof of the bound.** Let $D(s)$ count negative placements $1-X_i$
at most $s$. Consider the event
$$
 \min_j W_j\le .051,\qquad \max_j W_j\ge .14,\qquad
 D(.051)\le25,\qquad D(.14)\ge37 .
$$
The first and third conditions give $\hat k_{25}>0$. The lower
allowance is inactive and every fiducial polyline is strictly positive
at $25/500$. Neither part of the mask reaches this knot.

- The left criterion already passes at 24 even at depth one, since
  $20{,}000(1-24/500)^{500}<.001$.
- The second and fourth conditions give $K\le463$. At $K=463$,
  $1-s_U$ is the .025 quantile of $\mathrm{Beta}(37,464)$.
  It exceeds $26/500$ because
  $P\{\mathrm{Bin}(500,26/500)\ge37\}<.025$. Thus $k_R\ge26$
  after rounding, and decreasing $K$ only increases $k_R$.

By §3.2, tightening leaves that lower edge unchanged. Apply a union
bound within each sample and use independence between samples. The
miss probability is at least
$$
 \left[1-(989/998)^{500}-(899/998)^{500}\right]
 \left[P\{\mathrm{Bin}(500,.051)\le25\}
       -P\{\mathrm{Bin}(500,.14)\le36\}\right]>.506667 .
$$
This proof also covers the unfloored band, routing between these
two bands and any replacement floor using the same mask and tightening.
The [rational check](experiments/returned_band_checks.py) verifies the
inequality and checks both production cut routines.

**Smooth variants.** Convolve the placement density with a centered
Gaussian of scale $\epsilon$ and condition on $[0,1]$. The derivative
of the new density has the sign of the difference of two translated
Gaussian densities, so the density is positive and unimodal. As
$\epsilon\downarrow0$ the placement law converges in total variation
and the ROC converges uniformly. Couple the samples to agree with
probability tending to one and reuse the cloud. On the event above
the original lower edge is strictly positive almost surely while the
new truth at .05 tends to zero. Thus the same lower bound on limiting
miss probability holds for strict scoring. This gives smooth one-turn
examples with AUC arbitrarily close to .90. It supplies no smoothing
scale for a specified positive tolerance.

**Reproducing the simulation.** Starting from NumPy `default_rng(20261225)`,
draw 500 uniform negative placements, then 500 positive placements on
$[.0501,.1499]$, then a cloud seed with `rng.integers(2**31)` for
each replicate. Pass one minus the placements, negatives first, to
`fiducial_band_rs` with `m3_floor=True`, 20,000 draws and eight threads.

#### Protecting the initial plateau

Conditional on the positive sample, the number of negatives above
the highest positive is binomial with parameter $A(Y_{\max})$.
This parameter is at least the left endpoint of the support of
$A(Y)$ almost surely. Setting the parent's lower edge to zero through
the one-sided upper binomial confidence limit therefore protects all
zero-truth columns at the chosen tail level. Apply this proposed
change before the hull so tightening cannot import a positive value
from an earlier column. Positive-height misses remain possible. The
[large-sample result](fiducial_band_theory.md#62a-when-the-trim-cannot-keep-up-with-the-output-grid)
concerns the current rule even on curves without plateaus.

### 3.5 Width and Structural Properties

The hybrid is rank-invariant with shared tie resolution and randomization. Its edges are monotone, lie in $`[0,1]`$, and satisfy $`L\le U`$. The reported continuum band consists of opposite-side steps, as specified in the component documents.

Relative to the selected parent, either closure adds nonnegative width. Relative to the original unfloored band, default recalibration can make the net area change positive or negative. Recalibration and tightening each reduce area in their respective coupled comparisons; neither establishes a universal advantage over ELL or KS.

For reported grid points $`t_k`$, the conservative extension's area is

```math
W_{\mathrm{step}}(B)=\sum_k(t_{k+1}-t_k)\,[U(t_{k+1})-L(t_k)].
```

Simulation tables instead use trapezoidal integration of $`U(t_k)-L(t_k)`$; see [`fiducial_band.md` §2.2](fiducial_band.md#22-evaluation-grid) and [`ell_band.md` §3.3](ell_band.md#33-width-and-tail-adaptivity). Report post-closure area using an identified representation. The selected fraction of grid points is not the area cost: widening can propagate beyond the mask, tightening can remove part of the hull's room, and conservative step area couples adjacent columns.

### 3.6 Summary of Guarantees

| Property | Default hybrid | Scope |
|---|---|---|
| Unrestricted finite-sample population coverage | Not established | ELL level plus an unbounded parent exterior term |
| Contains its selected fiducial parent | Yes | The recalibrated parent, not generally the original raw band |
| Contains ELL on the floor region | Not generally after tightening | True before closure and under widening |
| In-region miss probability bounded by ELL level alone | Not established after tightening | True for the hull and widened band |
| Same coverage event as the unclosed hull | Yes | Monotone truths, including each global one-sided event |
| Equals its parent outside the mask | Yes | Native grid, tightened closure |
| Recalibrated hybrid nests inside original-depth hybrid | Yes | Same cloud, region, ELL component, level, and closure |
| Full-grid floor contains ELL | Yes | Equality with ELL is not automatic |
| Rank invariance and monotone valid edges | Yes | Component assumptions and shared tie resolution |
| Asymptotic calibration of the default hybrid | Not established | Requires control on the random exterior domain |
| Main-suite coverage | No significantly under-covering cell | Tested design, tolerance, and configurations in §3.7 |

### 3.7 Simulation Evidence

**Main suite, current defaults. [Empirical.]** The design is specified in [`simulation_spec.md`](simulation_spec.md); the component documents give its seven families, Latin-hypercube sampling, and parameter ranges. The runs in [`nov11`](../data/results/nov11/), [`nov11_p30`](../data/results/nov11_p30/), and [`nov11_p10`](../data/results/nov11_p10/) record `M3Floor()` settings in their metadata and use $`M=20{,}000`$, $`C=1`$. Select the matching prevalence within each directory; `nov11` also contains an additional 10% prevalence run at $`n=1{,}000`$.

The following summaries use $`n=30,100,300,1{,}000,3{,}000,10{,}000`$: 42 family-by-size cells per prevalence, with 6,000 datasets per cell (5,995 for Student-$`t`$). Coverage is checked on the native grid excluding **both** endpoints, counting only TPR exceedances greater than $`10^{-6}`$. These diagnostics do not check strict full-curve coverage at zero tolerance. “Cells below” counts 95% Wilson intervals entirely below nominal across all 126 cell–level combinations. Coverage columns are equal-weight cell means; the area column is the mean of cell mean-area ratios to KS at $`\alpha=.05`$, using trapezoidal grid area.

| Prevalence | Coverage, 95% | Coverage, 80% | Coverage, 50% | Worst cell, 95% | Cells below | Area ÷ KS, 95% |
|---|---|---|---|---|---|---|
| 50% | 0.982 | 0.910 | 0.723 | 0.969 | 0 | 0.59 |
| 30% | 0.981 | 0.907 | 0.717 | 0.969 | 0 | 0.60 |
| 10% | 0.980 | 0.905 | 0.716 | 0.967 | 0 | 0.68 |

The lack of detected under-coverage is evidence for these tested mixtures of shapes, not a distribution-free theorem. At nominal 50% coverage the hybrid is still substantially conservative. The [repair](../figures/readme/hybrid_repair.png), [miss-location](../figures/readme/hybrid_misses.png), and [floor-cost](../figures/readme/floor_cost.png) figures show which strata benefit and where the added width lies. Observed in-region miss rates remain useful diagnostics under tightening, but they should not be interpreted as validation of an ELL-only regional bound.

**Ablations and earlier variants. [Empirical.]** The [complement-trim report](experiments/complement_trim_report.md) isolates recalibration with widening and the earlier ELL allocation on 50 deliberately adversarial cells. Macro coverage at $`\alpha=.05`$ changes from .980 to .976 while mean paired area falls by 1.9%; at $`\alpha=.5`$, coverage changes from .729 to .680 and area falls by 3.5%. These are measurements of that configuration, not the current-default table above.

The [closure/split report](experiments/closure_split_report.md) separates closure from ELL class allocation. In its 46 typical closure cells, tightening the recalibrated hybrid changes coverage from .980 to .978 at $`\alpha=.05`$, with paired area ratio .944; at $`\alpha=.5`$, coverage changes from .716 to .686 with ratio .925. The split study separately supports using the sample-size allocation under imbalance. Historical statements that a full-region floor “is M3” describe observed equality in those experiments, not a general identity of the algorithm (§3.4).

---

## 4. Computational Considerations

### 4.1 Complexity and Shared Computation

Cloud generation, pointwise ranking, and tube extraction dominate, with the costs in [`fiducial_band.md` §4](fiducial_band.md#4-computational-considerations). The hybrid does not require a second cloud. With cached pointwise depths, complement trimming adds a minimum reduction over at most $`M|\mathcal J|`$ integers and an order-statistic selection. The left-cut scan takes at most $`n_0+1`$ binomial-tail evaluations, the right cut one Beta quantile, and the hull and closure $`O(n_0)`$ operations. ELL calibration is cached by class size and class level; its first-call cost can dominate, as described in [`ell_band.md` §4](ell_band.md#4-computational-considerations).

The Rust suite computes all original and recalibrated depths before extracting tubes. It reuses a tube for variants that select the same depth, then applies each region, ELL component, and closure. Multiple levels and floor configurations therefore share the generated cloud and rank cache. It does not redraw or reduce $`M`$ at larger $`\alpha`$.

### 4.2 Memory and Reproducibility

The main storage remains the float32 cloud and, when needed, the integer depth cache described in [`fiducial_band.md` §§4.2–4.3](fiducial_band.md#42-memory). Each region mask and pair of output edges requires $`O(n_0)`$ additional storage. Monte Carlo resolution and float32 ties have the same qualifications as the fiducial component; the floor does not eliminate them.

`fiducial_band_suite_rs` returns a `FiducialSuite` with `grid`, `bands[alpha][name]`, and `floor_regions[alpha][name]`. With the same integer seed and remaining arguments, each band's values match its separate `fiducial_band_rs` call. Reusing an already-advanced `numpy.random.Generator` is not the same initialization. Per-draw Rust RNG streams make the result independent of thread count. The Python/Torch reference path follows the same hybrid sequence but uses a different cloud RNG and is not bit-identical. Its floor still calls the Rust ELL implementation, so enabling the floor requires the extension there too.

### 4.3 Parameters and Porting Requirements

The inherited API is specified in [`fiducial_band.md`](fiducial_band.md). Floor-specific validation requires `rule` in `{"exact", "stage_f"}`, $`0<\epsilon<1`$, $`0<\delta<1/2`$, an optional $`0<\alpha_M<1`$, a valid fixed ELL split or `"sample_size"`, and `closure` in `{"widen", "tighten"}`. Use a Boolean for `recalibrate_trim`. `m3_floor=False` disables the method; `True` resolves to `M3Floor()`.

For a production port, preserve the shared labels and cloud, inclusive cut indices, original production trim subset, frozen region, empty-complement fallback, allowances at the selected depth, and closure-before-resampling order. The native mask is the **hull application region**, not a certificate that the final tightened band contains ELL there. Diagnostics should distinguish $`j_0`$, $`j_*`$, the mask, and the closure. The current suite exposes masks and bands but does not return the depths as public result fields.

For paired native-grid outputs:

```python
from studroc_paper.methods import M3Floor, fiducial_band_suite_rs

suite = fiducial_band_suite_rs(
    y_true=y_true,
    y_score=y_score,
    alphas=[0.05],
    m3_floors={"raw": False, "hybrid": M3Floor()},
    n_draws=20_000,
    random_state=0,
)
lower, upper = suite.bands[0.05]["hybrid"]
region = suite.floor_regions[0.05]["hybrid"]
```

The implementation sources are [`hybrid_floor.py`](../src/studroc_paper/methods/hybrid_floor.py), [`fiducial_band_rs.py`](../src/studroc_paper/methods/fiducial_band_rs.py), and the reference path in [`fiducial_band.py`](../src/studroc_paper/methods/fiducial_band.py). [`test_hybrid_floor.py`](../tests/test_hybrid_floor.py) covers cuts, fallback behavior, closure, nesting, resampling, and the two execution paths; [`test_fiducial_band_rs.py`](../tests/test_fiducial_band_rs.py) covers shared-cloud behavior.

### 4.4 `auto` Routing Between the Unfloored and Hybrid Bands

> **Note — calibrated, not yet implemented. [Empirical; model-based.]** The draws, the miss-rate model and the assurance test come from [`auto_rule_surface.py`](experiments/auto_rule_surface.py); its report is [`data/results/auto_rule/report.md`](../data/results/auto_rule/report.md). The recommended rule was chosen afterwards from that study's fitted worst-case grid (`grid.feather`). The search scored candidates by the share of safe settings they route to the unfloored band, not by raw grid share. Replicated paired cells confirm the settings it newly admits, the hybrid's benefit just past its frontier at small and moderate samples, and the unfloored band's safety on both sides of the ceiling up to 20,000 per class and beyond a larger class of 50,000 (see Evidence and Limitations). The rule `auto` adopts is a decision built on the two-check equivalent (see Adopted rule).

A user-facing `auto` mode needs to choose between the unfloored fiducial band (`m3_floor=False`) and the hybrid using only the class counts and the AUC. Where the unfloored band is safe it is the better choice, for three reasons:

- **Width.** It is narrower at small samples and high AUC. Paired on the same datasets, the hybrid's area averages 1.3–1.6 times the unfloored band's when the larger class has at most 50 cases, 1.13 at 150/150 and 1.04 at 500/500, averaged over AUC. Most of that excess comes from high AUC. At the AUCs the rule below routes to the unfloored band, the two areas agree within about 1% on average.
- **Calibration.** It is closer to nominal at large samples. With 5,000 or more in the larger class, the two areas agree within 1%, and the floor only pushes the miss rate further below 5%.
- **Speed.** It is much faster at large samples, because the ELL floor needs a fresh calibration for each new pair of class sizes. The cold timings for the unfloored band and the hybrid are:

  | Classes | Unfloored band | Hybrid |
  |---|---|---|
  | 1,000/9,000 | 0.5 s | about 24 s |
  | 10,000/10,000 | 0.8 s | about 26 s |

The floor is still needed elsewhere. Without it, the unfloored band's miss rate exceeds 5% at moderate imbalanced sizes, reaching 6.6% at 100/900, where the hybrid stays at or below 2.5%.

**Adopted rule (decision of 29 November 2026).** `auto` uses the two-check equivalent described below, with its ceiling applied only up to a larger class of 10,000. It uses the unfloored band when

```math
n_{\min}\,(1-\mathrm{AUC}) \ge 55
\qquad\text{and}\qquad
\bigl(n_{\max} > 10{,}000 \;\;\text{or}\;\; 1-\mathrm{AUC} \ge 0.057\sqrt{r}\bigr),
```

and the hybrid otherwise.

- **Why the two-check form.** It has the same shape as the study's recommended rule (below), with two constants instead of five, and routes nearly the same share of the safe settings: 81.3% against 81.7%.
- **Why no ceiling above a larger class of 10,000.** In the step 3 cells just outside the ceiling, at 10,000–20,000 per class and ratios 1–9, the unfloored band missed 3.0–3.4%. The hybrid changed no cell's miss rate, and its areas matched the unfloored band's within about 1%. There the floor costs about 25 s on a cold call and buys nothing measurable.
- **Why the corner count stays above 10,000.** The step 3 cells had 200–600 minority cases past the corner. Where $`n_{\min}(1-\mathrm{AUC})<55`$ above 10,000, the model's best estimate reaches 64%: Student-$`t`$ with 1.35 degrees of freedom at 550/10,450 and AUC 0.99. The sparse draws there miss at 4–9.5%, against 3.7% at larger corner counts.
- **What the decision accepts.**
  - **Below a larger class of 10,000.** The rule admits 5 grid settings that fail the 90% test. All have a minority class of 138–159, a class ratio of 19 and AUC 0.55–0.60, with σ₊/σ₋ = 5 and the negatives as the minority. Their best-estimate miss rates are 4.2–4.6%, and their posterior probabilities of exceeding 5% are 11–29%. The study's recommended rule refuses them through its floor and $`r^{1/6}`$ term.
  - **Above a larger class of 10,000.** The rule admits 4,016 grid settings, against 2,114 for the recommended rule. The best estimate exceeds 5% at 1,574 of them. Those settings lie mostly above AUC 0.95, with Student-$`t`$ at 3.8–6 degrees of freedom as the worst case, and reach 22% at AUC 0.99 with 5,770/75,000 and the positives as the minority.
  - **What has been replicated there.** Replicated cells above 10,000 reach only AUC 0.97, and none sits in that high-AUC region. Model-free, the 16,149 study draws the decision newly admits above 10,000 missed 3.85% (interval 3.55–4.15%). Those draws average over shapes rather than taking the worst case.
  - **Why that is accepted.** Above 10,000 the unfloored band's misses are tiny. Their median size is 0.0002–0.0011 in TPR, and their 99th percentile is 0.025–0.043, against 0.15 below 10,000. At the draws nearest the model's worst case, AUC 0.98 or more, 8.0% of 75 missed (interval 3.0–16.6%), and none by more than 0.01. The hybrid would not recover them. In step 3's paired cells it fixed 21 of 134 misses and added 15, and thinning leaves it slightly narrower. The replication cells were therefore not run (report §8, step 5). A user who wants the floor can request the hybrid.

**Rule recommended by the study.** Use the unfloored band when all three inequalities hold, and the hybrid otherwise. Here $`n_{\min}`$ and $`n_{\max}`$ are the smaller and larger class counts, and $`r=n_{\max}/n_{\min}`$ is the class ratio:

```math
n_{\min} \ge 150,
\qquad
n_{\min}\,(1-\mathrm{AUC}) \ge 50\,r^{1/6},
\qquad
1-\mathrm{AUC} \ge 0.05\sqrt{r}.
```

- **Corner count.** $`n_{\min}(1-\mathrm{AUC})`$ is roughly the number of minority cases that fall on the wrong side of a random majority case. Those are the cases that populate the ROC's corners. The check asks for at least 50 of them at balance, rising mildly with imbalance (65 at 4:1, 82 at 19:1).
- **AUC ceiling.** The AUC may be at most 0.95 at balance, 0.90 at 4:1, 0.85 at 9:1 and 0.78 at 19:1.
- **Floor.** The smaller class needs at least 150 cases.

The corner count binds at small samples and the ceiling at large ones. They cross at $`n_{\min}=50\,r^{1/6}/(0.05\sqrt r)`$: about 1,000 at balance, 630 at 4:1 and 375 at 19:1.

**Why this shape.** The fitted model's safe frontier has two regimes, and the rule follows both:

- **A steep part at small samples.** At balance the largest safe AUC rises from 0.71 at a minority class of 160 to 0.94 at 950. Along that stretch $`n_{\min}(1-\mathrm{AUC})`$ stays between 45 and 55, so an exponent of 1 on $`1-\mathrm{AUC}`$ tracks it. That is a constant expected count of corner cases.
- **A ceiling at large samples.** From a minority class of 1,600 to 10,000, the safe limit at balance stays at an AUC of about 0.956 instead of continuing to rise. Under imbalance the ceiling comes down: about 0.92 at 4:1 within the calibrated range, and about 0.85 at 19:1, where it is extrapolated.

No single power-law corner check fits both regimes. The earlier candidates used $`n_{\min}(1-\mathrm{AUC})^2`$:

- **At moderate sizes it is too strict.** At 250–1,000 per class it stops 0.04–0.10 in AUC short of the safe limit.
- **At large sizes it is too loose.** It keeps raising the admitted AUC past the ceiling: to 0.958 at 10,000 per class and 0.966 at 15,000. At those settings the model's best estimate is above 5%.

**Routing table.** Each cell gives the largest AUC routed to the unfloored band by the recommended rule, then by the earlier two-check rule ($`n_{\min}\ge160`$, $`n_{\min}(1-\mathrm{AUC})^2\ge18`$). The third figure is the largest AUC up to which every grid setting passes the 90% test. Rows are the grid sizes nearest the labels. Safe limits are at grid resolution, about 0.01–0.02 in AUC. "None" means that even AUC 0.55 fails. A † marks a larger class above 10,000, where the test is not enforced:

| $`n_{\min}`$ | Ratio 1 | Ratio 4 | Ratio 19 |
|---|---|---|---|
| 105 | hybrid / hybrid / none | hybrid / hybrid / none | hybrid / hybrid / none |
| 240 | 0.792 / 0.726 / 0.811 | 0.738 / 0.726 / 0.811 | 0.660 / 0.726 / 0.750 |
| 479 | 0.896 / 0.806 / 0.902 | 0.869 / 0.806 / 0.890 | 0.782 / 0.806 / 0.792 |
| 956 | 0.948 / 0.863 / 0.942 | 0.900 / 0.863 / 0.902 | 0.782 / 0.863 / 0.846 † |
| 2,889 | 0.950 / 0.921 / 0.956 | 0.900 / 0.921 / 0.924 † | 0.782 / 0.921 / none † |
| 10,022 | 0.950 / 0.958 / 0.956 † | 0.900 / 0.958 / none † | — |

At 956 per class and balance, the rule's limit of 0.948 lies between the last passing grid AUC (0.942) and the first failing one (0.949). Everywhere else the rule stays below the safe limit within the calibrated range.

**What "safe" means.** A miss is a dataset whose band fails to contain the true ROC somewhere, so the target miss rate at $`\alpha=.05`$ is 5%. A Bernoulli Gaussian-process model of the miss rate is fitted to about 2.6 million simulated datasets. A rule may admit a setting only if the model gives at least **90% posterior probability** that the worst-case miss rate there is at most 5%. The worst case is taken over two families:

- Student-$`t`$ location shift, with 1.1–30 degrees of freedom.
- Heteroscedastic Gaussian, with $`\sigma_+/\sigma_-`$ from 0.2 to 5.

It is also taken over which class is the minority.

The test is enforced for every setting with $`n_{\max}\le 10{,}000`$, the extent of the dense paired data. Above that size the posterior exceedance mostly reflects sparse data, so the rule is checked against replicated cells instead (see Limitations). Grid shares in this section count unweighted points of the evaluation grid: log class size, probit AUC and ten class ratios. They compare candidate rules and do not estimate how often users are routed.

**Mechanism.** Two failure modes bind along the frontier:

- **Small samples: heteroscedastic corners.** Up to a minority class of about 1,000, the binding worst case is almost always the heteroscedastic Gaussian at an extreme spread ratio. At 150–400 cases $`\sigma_+/\sigma_-`$ is 0.2, mostly with the negatives as the minority; above that it is about 1.8. Below a minority class of 150 these shapes fail at every AUC: at 90–120 cases they fail even at AUC 0.55–0.60. Hence the floor.
- **Large samples: heavy-tailed hooks.** Above about 1,000, Student-$`t`$ with 5–9 degrees of freedom and the positives as the minority takes over. The unfloored band fails when the ROC has a convex hook in a corner that few minority observations reach ([`fiducial_band_theory.md` §7.4](fiducial_band_theory.md#74-convex-hooks-exact-geometry-approximate-risk)). The data cannot resolve the hook, and the within-gap linear completion assumes there is none.
  - **What is established.** The model shows these failures persisting at high AUC as the samples grow, so the safe limit stops rising. The ceiling is that observation, made into a check.
  - **What is not.** That it is the hook that stops shrinking relative to the data is an interpretation, not derived.
  - **Imbalance.** Lengthening the majority class's plateau beside the corner lowers the ceiling, which the $`\sqrt r`$ term charges.

**Evidence. [Empirical.]**

- **Grid test.** Within the calibrated range the rule admits no setting that fails the 90% test. Its highest posterior probability of a miss rate above 5% there is 7.5%, and its highest best-estimate miss rate is 4.64%. It routes 81.7% of the safe settings to the unfloored band; the earlier two-check rule routes 70.1%.
- **Prediction.** In five-fold cross-validation, predicted miss rates between 2% and 12% are within 0.5 percentage points of the observed rates. Near 5% the model slightly over-predicts misses, which errs toward caution.
- **Replicated cells.** 54 fixed settings, including the 28 validation cells below, were each simulated 300–2,000 times at worst-case shapes near the rules' edges. In 50 of them the 95% interval contains the model's estimate. Three have fewer misses than predicted. One has more: σ₊/σ₋ = 1.8 at AUC 0.87 and 400/1,600 (4.7% against 3.5%), which the rule routes to the hybrid and which is not significantly above 5%.
  - The rule sends every cell whose model estimate exceeds 5% to the hybrid. That includes the only cell significantly above 5%: σ₊/σ₋ = 0.2, AUC 0.83, 320/160, with 7.3% misses.
  - It admits nine cells, all with a larger class of 20,000 or more. Their observed miss rates are 2.5–5.1%, none significantly above 5%. The highest are Student-$`t`$ with 3.8 degrees of freedom: AUC 0.914 at 20,000/20,000 (5.1%, interval 3.9–6.6%) and AUC 0.924 at 40,000/20,000 (4.6%).
  - Three cells the earlier rule admitted now go to the hybrid. They are σ₊/σ₋ = 2.24 at AUC 0.924 and 3,300/62,700 (observed 5.0%), and Student-$`t`$ at AUC 0.924 with ratio 4 at 34,800/8,700 (3.1%) and 60,000/15,000 (3.7%).
- **Model-free, on this study's rounds.** Of the 263,524 draws from the study's own rounds, the rule admits 89,102, and 2.79% of them missed (upper 95% bound 2.90%). On the rounds before the paired validation, grouped by family, class ratio and third of the shape range, no group with at least 200 draws is significantly above 5%. The highest is Student-$`t`$ at ratios 1–2.33 with 3.3–10 degrees of freedom: 4.29% of 2,587 draws, upper bound 5.14%. That group sits closest to the ceiling and is the first place to watch. The earlier studies' trial-level draws are not included in this check.
- **Routing on the empirical AUC.** On the same draws, routing on the empirical AUC instead of the true AUC moves the miss rate among admitted draws from 2.79% to 2.82%.
  - About 2.5% of the draws change band. Those newly admitted miss at 8.6%, and those newly excluded at 6.3%: both groups lie at the boundary, so the effects mostly cancel.
  - The effect is small in aggregate. At the worst cells near the frontier it is also bounded: see the paired validation below.
- **Paired validation of the frontier.** 16 cells, 1,000 draws each, computed the unfloored band and the hybrid on the same fiducial cloud. These are the report's §8 steps 1 and 2.
  - **New admits.** 10 cells sit 0.01–0.02 in AUC inside the rule's limit, at a minority class of 300–1,900 and AUC 0.80–0.945. The earlier two-check rule sent all of them to the hybrid, and the two-check equivalent below admits 5. The unfloored band missed 1.7–4.2% there, none significantly above 5%. The closest was σ₊/σ₋ = 0.2 at 300/300 and AUC 0.82: 4.2%, interval 3.0–5.6%. Routed draw by draw on the empirical AUC, no cell misses more than 4.5%.
  - **Just past the frontier.** Six cells lie 0.03–0.04 in AUC beyond the limit, or in the floor region. Every rule considered routes them to the hybrid. Outside the floor region the hybrid cut the pooled miss rate from 3.4% to 2.3%, significantly so in three of five cells, at a mean area penalty of 1–2% (10% at σ₊/σ₋ = 0.2).
  - **The exception is σ₊/σ₋ = 0.2 at small samples.** There the hybrid misses at about nominal (4.8–5.0%), while the unfloored band misses 3.6–4.2%. In the floor-region cell (120/120, AUC 0.60) the difference is significant (paired p = 0.02). Neither band exceeds 5%, so routing there is safe but buys no coverage.
- **Paired validation of the ceiling.** Four pairs of cells, 300–500 draws each, straddle the ceiling at a larger class of 10,000–20,000 and ratios 1–9. These are the report's §8 step 3.
  - **No cell fails, on either side.** The unfloored band missed 3.0–5.4% inside the ceiling and 3.0–3.4% outside it. The highest cell is σ₊/σ₋ = 2.24 at AUC 0.845 and 2,000/18,000: 5.4%, interval 3.6–7.8%. The hybrid misses 5.8% there, so routing cannot help.
  - **The hybrid changes nothing at these sizes.** No cell's paired difference is significant (p ≥ 0.42). Pooled, the outside cells miss 3.2% unfloored and 2.9% hybrid, the inside cells 4.2% and 4.2%, and the two bands' areas agree within about 1%.
  - **So the ceiling is not supported there.** The miss rate does not rise past it, and the hybrid buys no coverage. Above a larger class of 10,000 the ceiling costs compute without improving coverage. Two of the outside cells, at ratios 4 and 9, are ones the earlier two-check rule admitted.
- **Beyond a larger class of 50,000.** Four unpaired cells, 300 draws each, sit where the model's best estimate exceeds 5%: 3,000/57,000 to 60,000/6,000, AUC 0.60–0.80. Every rule considered admits them. They missed 3.3–4.7%, none significantly above 5%. These are the report's §8 step 4.

**Calibration status.**

| Parameter | Value | Basis | How well pinned |
|---|---|---|---|
| Corner exponent on $`1-\mathrm{AUC}`$ | 1 | Best of {0.75, 1, 1.25, 1.5} | Well. The safe frontier at balance has a constant $`n_{\min}(1-\mathrm{AUC})`$ of 45–55. |
| Corner constant | 50 | Least slack at 90% assurance (48.5), rounded up | Well, within the two families and $`n_{\max}\le10{,}000`$ |
| Corner ratio exponent | 1/6 | Best of {0, 1/6, 1/3} | Moderately. 1/4 is also safe but routes 80.6% of the safe settings instead of 83.9% (fit before the paired validation). |
| Ceiling | $`0.05\sqrt r`$ | Least slack (0.0474), rounded up | At balance, well: the plateau is measured to 10,000 per class. Under imbalance, weakly: above $`n_{\max}=10{,}000`$ it rests on sparse data. |
| Floor on $`n_{\min}`$ | 150 | Rounded up from 130, the least the search allowed | Well |
| Assurance | 90% | Judgement | — |

**A two-check equivalent.** `auto_rule_surface.py` searches with this objective and rounds to two significant figures. Its best rule drops the floor and the ratio term from the corner count:

```math
n_{\min}\,(1-\mathrm{AUC}) \ge 55,
\qquad
1-\mathrm{AUC} \ge 0.057\sqrt{r}.
```

Fitted before the paired validation, it passed the same test and routed 83.6% of the safe settings, against 83.9% for the recommended rule. The refit with the paired cells changes that. It now admits 5 unsafe settings, all at a minority class of 138–159, a class ratio of 19 and AUC 0.55–0.60, where the worst case is σ₊/σ₋ = 5 with the negatives as the minority. There its posterior probability of a miss rate above 5% reaches 29%. The recommended rule's floor and $`r^{1/6}`$ term exclude those settings. The two rules otherwise route alike: 81.3% of the safe settings against 81.7%, and 166 doubtful settings beyond $`n_{\max}=10{,}000`$ against 194. The refit's own search adds a cap on the class ratio instead: $`r \le 13`$, $`1-\mathrm{AUC} \ge 0.057\sqrt r`$ and $`n_{\min}(1-\mathrm{AUC}) \ge 48`$. Either way, small and very imbalanced samples need a third check. The floor and the ratio term are therefore kept, not only for round constants.

**Earlier candidates.** The study's report proposed two rules that pass the same test:

| Rule | Checks | Grid share | Safe settings routed to the unfloored band | Admitted beyond $`n_{\max}=10{,}000`$ with best estimate above 5% |
|---|---|---|---|---|
| **Recommended** (above) | 3 | 28.8% | 81.7% | 194 |
| Two-check: $`n_{\min}\ge160`$, $`n_{\min}(1-\mathrm{AUC})^2\ge18`$ | 2 | 30.4% | 70.1% | 437 |
| Three-check: $`n_{\min}\ge210`$, $`\mathrm{AUC}\le0.94`$, $`n_{\min}(1-\mathrm{AUC})^2/r^{1/3}\ge8`$ | 3 | 30.1% | 74.6% | 358 |

The two-check rule admits more of the grid in total, and that is not a sign of a better rule. The report's search maximised grid share but held only settings with $`n_{\max}\le10{,}000`$ to the test. Admitted settings beyond that size counted as gain without being tested. This favoured rules that extend far into the sparse region.

**Trade-off against the two-check rule.**

- **What the recommended rule gains.** It routes 2.7% of the grid that the two-check rule sends to the hybrid. All of it lies inside the calibrated range: a minority class of about 280–1,900, AUC 0.76–0.93, mostly near balance. There the hybrid would have cost about 0.2% in area on average (90th percentile about 3%) and 0.3–1 s.
- **What it gives up.** The two-check rule admits 4.3% of the grid that the recommended rule does not. 93% of that lies beyond $`n_{\max}=10{,}000`$, at AUC 0.83–0.96: large imbalanced high-AUC data that the model cannot vouch for. There the hybrid is about as wide but slower, about 25 s on a cold call.
- **Overall.** The recommended rule exchanges compute at large samples for coverage assurance. The ELL lookup table of precomputed calibration levels ([`ell_band.md` §4.4](ell_band.md#44-warm-started-calibration-from-a-table-of-levels-proposed)) would cut that compute to about one crossing-probability evaluation.

**Limitations.**

- **Smooth shapes only.** No rule based on $`(n,\mathrm{AUC})`$ can protect against slivers or jumps in the ROC ([`fiducial_band.md`](fiducial_band.md) Proposition 2; theory §12.3). Only the two modelled families are covered. They are the known failure modes, but other score distributions are untested.
- **Beyond $`n_{\max}=10{,}000`$.** The rule admits 2,114 grid settings there, and 1,022 of them fail the 90% test.
  - At 828 of those, the estimated miss rate is below 5% and only its uncertainty fails.
  - The other 194 lie at $`n_{\max}`$ of 59,600 or more, including AUC 0.55. There the model has few draws, and its estimate, up to 5.8%, carries the trend at the edge of its data into that region. The replicated cells in that range measured 2.5–5.1%, and the four step 4 cells 3.3–4.7%. This looks like a large-sample effect, possibly the thinning below, rather than corner hooks.
- **Ceiling under imbalance.** The ceiling's $`\sqrt r`$ dependence is fitted mainly where $`n_{\max}`$ exceeds 10,000 and data are sparse. The step 3 cells found no excess just outside it, at ratios 1–9 and a larger class of 10,000–20,000. The ceiling may therefore be stricter than necessary there, especially at 19:1, where it is 0.78. Those cells had 300–500 draws each, which resolves a miss rate to about ±2 percentage points, so an excess of about 1 point is not ruled out.
- **Hybrid at large samples.** At a larger class of 10,000–20,000 the hybrid neither fixes misses nor costs width. The one cell near 5% misses as often under both bands. Large samples need a remedy other than the floor, if any.
- **One level only.** The rule is calibrated at $`\alpha=.05`$. In the paired cells near the frontier, every cell stays below nominal at α = 0.10 and 0.20. So do the ceiling cells. At α = 0.01, two frontier cells reach 1.0% and 1.6%, and three ceiling cells reach 1.4–1.6%, so a stricter rule may be needed at small α.
- **Adopted rule at high AUC above $`n_{\max}=10{,}000`$.** Dropping the ceiling there rests on step 3's cells, which sit 0.02–0.05 in AUC outside it. At AUC 0.98–0.99 the model expects 7–22% misses at the worst Student-$`t`$ shapes, and no replicated cell tests it. Existing draws put those misses below 0.01 in TPR, so the excess, if real, is not practically visible (see Adopted rule).
- **Thinning.** At large samples the band is computed on a thinned grid of about 1,000 trim columns. In a Gaussian-limit simulation this kept the miss rate below 5% through $`n=10^6`$: 2.7%, 2.9% and 4.3% at $`n=`$ 20,000, 100,000 and $`10^6`$. The margin is shrinking, so the rule is untested beyond that size.

The replicated cells that address these limitations are specified in the report's [§8](../data/results/auto_rule/report.md#8-validation-plan-for-the-frontier-shaped-rule).

---

## 5. Complete Pseudocode

The named component operations below are the algorithms specified in the linked fiducial and ELL documents. Indices are zero-based except for the one-based trim depths.

```text
HYBRID(y, score, alpha=.05, M=20000, C=1, floor=M3Floor(), output_size=None):
    validate the inherited arguments and floor settings
    labels = merged labels after one shared tie-resolution step
    n0, n1 = class sizes
    grid[k] = k / n0, k = 0,...,n0
    khat = empirical positive counts, with khat[n0] = n1
    J = production_trim_rows(n0 + 1), or all columns if it returns None
    cloud = FIDUCIAL_CLOUD(labels, M, rng)
    a = 1 - (1 - alpha)^C
    j0 = TRIM_DEPTH(cloud, J, a)

    k_sat = first k with khat[k] == n1
    K = n0 - k_sat
    if floor.rule == "exact":
        kL = first k with BinomialSF(j0 - 1; M, (1 - k/n0)^n0) <= floor.eps
        if K == n0:
            kR = 0
        else:
            sU = BetaQuantile(1 - floor.delta; K + 1, n0 - K)
            kR = max(0, n0 - ceil(n0 * sU - 1e-9))
    else:
        kL = min(n0, ceil(log(M + 1)))
        kR = max(0, n0 - K - ceil(2 * sqrt(max(K, 1))))
    A[k] = (k <= kL) or (k >= kR)

    j_star = j0
    if floor.recalibrate_trim:
        J_prime = [k in J where not A[k]]
        if J_prime is not empty:
            j_star = TRIM_DEPTH(cloud, J_prime, a)
    assert j_star >= j0

    LF, UF = POINTWISE_TUBE(cloud, j_star, all native columns)
    LF, UF = FIDUCIAL_CORNER_ALLOWANCES(LF, UF, khat, n1, j_star, M)
    alphaM = alpha if floor.alpha is None else floor.alpha
    LM, UM = ELL_FROM_LABELS(labels, alphaM, floor.split_ratio,
                            assume_r0_zero=False, native_grid=True)
    hullL = where(A, min(LF, LM), LF)
    hullU = where(A, max(UF, UM), UF)
    if floor.closure == "tighten":
        L = forward_cumulative_max(hullL)
        U = reverse_cumulative_min(hullU)
    else:
        L = reverse_cumulative_min(hullL)
        U = forward_cumulative_max(hullU)
    L, U = clip(L, 0, 1), clip(U, 0, 1)
    if output_size is not None:
        output_grid = linspace(0, 1, output_size)
        L = L[floor(output_grid * n0)]
        U = U[min(ceil(output_grid * n0), n0)]
        grid = output_grid
    return grid, L, U
```

The suite retains `A` on the native grid as additional output. Neither the region nor the cloud is regenerated after selecting `j_star`.

---

## 6. Formal Specification

### 6.1 Algorithm 1: Localized ELL–Fiducial Hybrid

**Input:** Binary labels and real scores satisfying §1; $`\alpha\in(0,1)`$; $`M\ge100`$; $`C>0`$; the floor settings in §1; optional output grid size at least two; shared tie-breaking and RNG state.

**Output:** A grid and monotone edges $`0\le L\le U\le1`$, with $`L(0)=0`$, $`U(1)=1`$, interpreted by conservative step extension. The target is population simultaneous coverage; the proved bound is Proposition 1.

#### 1. Original Depth

Reduce the sample to $`\lambda`$ and $`\hat k`$. Generate the cloud and compute $`j_0=j(\mathcal J,1-(1-\alpha)^C)`$ using the fiducial specification.

#### 2. Frozen Region

Compute $`K=n_0-\min\{k:\hat k_k=n_1\}`$. Use §2.2 and §2.3, or the Stage F formulas of §2.4, to construct $`A=\{0,\ldots,k_L\}\cup\{k_R,\ldots,n_0\}`$.

#### 3. Selected Parent

Use $`j_*=j(\mathcal J\setminus A,a)`$ if recalibration is enabled and the complement is nonempty; otherwise $`j_*=j_0`$. Build the full native-grid tube and apply all fiducial allowances at $`j_*`$.

#### 4. ELL Hull

Build ELL at $`\alpha_M`$ from the same labels and the specified class split. Take the pointwise hull on $`A`$, leaving the selected parent elsewhere.

#### 5. Closure and Reporting

Apply the configured cumulative closure, clip to $`[0,1]`$, and only then resample conservatively if requested. Preserve the native-grid mask in any region diagnostics.

---

## References

- [`fiducial_band.md`](fiducial_band.md): fiducial cloud, rank-depth trimming, allowances, and inherited computational conventions.
- [`ell_band.md`](ell_band.md): ELL calibration, class allocation, composition, and its finite-sample guarantee.
- [`fiducial_band_theory.md`](fiducial_band_theory.md), §§8, 10–12: hybrid coverage transfer, boundary certificates, closure, nesting, and ELL directional bounds.
- [`complement_trim_report.md`](experiments/complement_trim_report.md) and [`closure_split_report.md`](experiments/closure_split_report.md): paired ablations and their configurations.
- [`simulation_spec.md`](simulation_spec.md): current-default simulation design and evaluation metrics.
