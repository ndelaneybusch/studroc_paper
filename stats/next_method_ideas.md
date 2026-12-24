# Next ROC bands: proposals and live threads

*Updated 2026-12-23, second pass. Earlier versions are in git. Measurements from
finished studies are in the [research record](research_record.md).*

**Where we are.** One construction, the [path-tail band](path_tail_band.md), now
supports three different claims. They need different levels and should not be
blurred together.

| Claim | Level | Status |
|---|---|---|
| **Near nominal on regular curves** | From the diagonal ROC, on the local scale of §4 | Best calibrated band we have. Coverage .947–.973, .82–.88 and .55–.65 at nominal .95, .80 and .50 on the main suite's families at 50/50 and 90/10 |
| **Covers every ROC** | From the worst staircase found | Searched, not proved. .73–.94 of M3's area on nine shapes at 50 and 150 per class. The [asymptotic constant](path_tail_constant.md) does not certify these finite levels |
| **Finite-sample theorem at a stated level** | A different band: a rounded class region with a local certificate (§5) | Proved up to floating-point error. .86–1.10 of M3's area at 300 per class |

**Recommendation.** Develop the path-tail band with local levels as the
replacement for the fiducial cloud, floor and router. Report the diagonal level
as the default and the staircase level as the conservative option. Keep the new
region band as a candidate successor to M3, not as the main line.

## 1. The target

Simultaneous coverage of the population ROC,
$P_R\{L(t)\le R(t)\le U(t)\ \forall t\}\ge1-\alpha$, with coverage near
$1-\alpha$ at every α and small width.

- **Coverage depends only on $(R,n_0,n_1,\alpha)$** for a rank-based band, so any
  named curve can be simulated exactly.
- **Unseen mass is unavoidable.** AUC and class sizes cannot reveal it.
- **A finite shape library can refute a rule but cannot certify it.**
- **Smoothness alone is not a useful restriction.** Smooth increasing curves reach
  the same worst case as staircases ([path-tail §3](path_tail_band.md)). A
  class-restricted claim needs a quantitative bound on shape.

## 2. Where the production methods stand

| Method | Strength | Limitation |
|---|---|---|
| Fiducial, $C=1$ | Narrow on regular curves | Strict coverage tends to zero on a fixed step ROC |
| Hybrid | No main-suite cell significantly below nominal | Limiting coverage at most one half on a fixed two-jump ROC. Covers .67–.75 at nominal .50 from 50 per class up |
| M3 (ELL composition) | Finite-sample theorem | Wide. Covers .92–1.00 at nominal .50 |
| Frey-optimized composition | Same theorem, tuned to a reference | Still a rectangle in the two class errors |

## 3. The path-tail band

### 3.1 Construction and settled theory

With $p_i$ positives above the $i$-th negative and independent
$I\sim\mathrm{Bin}(n_0,t)$, $J\sim\mathrm{Bin}(n_1,r)$,

$$
 A_U(t,r)=P(J\le p_{I+1}),\qquad A_L(t,r)=P(J\ge p_I),
$$

and the band keeps every $r$ with both values at least $\ell$. It is the
full-bracket fiducial tube with infinitely many draws. At a fixed level it has no
cloud, completion rule or corner patch. The proofs are in
[path-tail theory](path_tail_band.md) and the [rate note](path_tail_rate.md):

- **The pointwise calculation is not new.** It is quantile melding (Fay, Proschan
  and Brittain 2015), and its undercoverage is known (Frey and Zhang 2024). The
  distinct part is simultaneous calibration along an unknown curve. See
  [references §H](literature_references.md).
- **Pointwise error is at most** $g(\ell)=\ell\{1+\ln(1/\ell)\}$ per direction, and
  the logarithm is real at corners.
- **With $s\ge1$ jumps before FPR 1**, the miss probability is at most
  $(2s-1)g(\ell)+2\ell$. An earlier version of this file wrongly treated the foot
  of the first jump as automatic.
- **Staircases attain the unrestricted worst case at the same level.**
- **The honest common level has order** $1/[\log h\,(\log\log h)^2]$, with
  $h=\min(n_0,n_1)$, under polynomial imbalance. On the normal scale, the extra
  cost over a one-sample Berk–Jones band vanishes as $h$ grows.

**Theory update.** The [survival argument](path_tail_constant.md)
derives the proposed limiting constant on both scales. Dense staircases
with proportional logit clocks attain the bound. Dense staircases that
traverse mostly one axis at a time can have negligible risk at the same
cutoff. The [concavity argument](path_tail_concavity.md) gives a
separate reason for diagonal calibration when the **population** ROC
is concave. At five per class the largest exact diagonal cutoff for
95% can still give coverage below 94.5% on a strictly concave curve
arbitrarily close to the diagonal. Keep the empirical and asymptotic
claims separate.

### 3.2 Coverage on the paper's own families

Seven families, about 1,200 datasets per family and design, one dataset per
Latin-hypercube point. The level comes from the diagonal ROC and depends only on
$(n_0,n_1,\alpha)$. Hybrid values are from the stored runs, on different datasets
from the same design. Ranges are over families.

| Classes (neg/pos) | Coverage at .95 | At .80 | At .50 | Hybrid at .95 / .80 / .50 | Area ÷ hybrid at .95 |
|---|---|---|---|---|---:|
| 15/15 | .957–.969 | .85–.88 | .64–.67 | .99 / .94–.97 / .82–.90 | .64 |
| 50/50 | .961–.975 | .85–.88 | .61–.66 | .98–.99 / .90–.92 / .71–.74 | .77 |
| 90/10 | .951–.971 | .84–.88 | .62–.69 | .98–.99 / .90–.92 / .73–.75 | — |
| 150/150 | .957–.973 | .83–.88 | .56–.68 | .98–.99 / .89–.92 / .68–.72 | .87 |
| 270/30 | .942–.970 | .84–.86 | .58–.66 | .98 / .89–.91 / .67–.71 | .88 |

The lowest cell, Weibull at 270/30, is 1.2 standard errors below nominal. The
last column's 300-observation rows use only about 80 path-tail areas per family.

### 3.3 The worst case

Searched critical scores $z=\Phi^{-1}(1-\ell)$ at α = .05, re-estimated on fresh
samples. A larger $z$ means a wider band.

| Classes | Diagonal | Worst staircase found |
|---|---:|---:|
| 15/15 | 1.63 | 2.41 |
| 50/50 | 2.09 | 2.84 |
| 150/150 | 2.44 | 3.08 |
| 300/300 | 2.58 | 3.25 |
| 1,000/1,000 | 2.71–2.76 | 3.40 |
| 270/30 | 2.29 | 2.85 |

These are lower bounds on the true worst case. From 50 per class up, the worst
curve is now a diagonal staircase with about $.7\sqrt h$ corners equally spaced in
$2\arcsin\sqrt t$, evaluated without search ([rate notes §7](path_tail_rate.md)).
The random-walk search had found 2.82, 3.01, 3.18 and 3.26 at 50, 150, 300 and
1,000 per class. **Widths and coverages quoted at the "worst staircase" level
elsewhere in this file used the earlier, smaller scores.**

### 3.4 Where the diagonal level fails

- **Small samples and strongly unequal spreads.** At 15 per class the common level
  covers .919–.920 for binormal curves with SD ratio 5 or 1/5, and .922 for
  $t_{1.1}$ (20,000 paths each). At 50 per class the same SD ratios cover
  .944–.945. The suite averages in §3.2 hide this.
- **Staircases.** At 50 per class it covers .74 on five equal steps and .78 on twelve
  logit steps. It carries no uniform claim.
- **Very high AUC at large α.** Above AUC .95 it still over-covers at nominal .50,
  by .13–.34 across the designs in §3.2. Local levels reduce this but do not
  remove it.
- **The local scale has not been checked on these hard smooth curves at 15 per
  class.**

## 4. Local levels: the main improvement

**Idea.** Near the ends only one class matters, so the logarithmic corner penalty
disappears there. A common level still charges it everywhere, which is why the
staircase-calibrated band was wide at high AUC. Replace each tail value by its
sharp pointwise null probability,

$$
 H_U(t,r)=P_{t,r}(B_U\le A_U),
$$

where $B_U$ is the smallest score any curve through $(t,r)$ can produce
([path-tail §§2 and 7](path_tail_band.md)). A common level for $H$ is a
position-dependent level for $A$.

**Width.** Area relative to M3 at α = .05. Each scale is calibrated to its own
worst staircase, or to the diagonal.

| True ROC | 50/50 worst: common | 50/50 worst: local | 150/150 worst: common | 150/150 worst: local | 50/50 diagonal: local |
|---|---:|---:|---:|---:|---:|
| Diagonal | .76 | .77 | .74 | .76 | .62 |
| Binormal .8 | .76 | .77 | .75 | .76 | .60 |
| Binormal .95 | .79 | .75 | .78 | .76 | .54 |
| Binormal .99 | .83 | .73 | .83 | .74 | .47 |
| $t_2$ .95 | .84 | .82 | .86 | .86 | .60 |
| $t_2$ .99 | .86 | .77 | .89 | .82 | .50 |
| One step | .89 | .89 | .92 | .94 | .69 |

Local levels save 7–12% at AUC .99 under worst-case calibration and cost at most
2% elsewhere. Under diagonal calibration at 50 per class they save 18–19%.

**Calibration.** On the seven families with the diagonal's local level:

| Classes | At .95 | At .80 | At .50 |
|---|---|---|---|
| 50/50 | .947–.963 | .82–.86 | .55–.61 |
| 90/10 | .953–.973 | .84–.88 | .57–.65 |

**What is not settled:**

- The worst-case search was shorter: $z$ = 2.43 at 50 and 2.55 at 150 per class.
  It checked corners and segment midpoints, though the extremum of $H$ can lie
  elsewhere.
- $H$ is not monotone and its acceptance set can be disconnected. The probe
  reported the outer hull. A production version should use the monotone majorant
  of path-tail §7 and be recalibrated with it.
- $H$ is one choice of level surface. Choosing the surface to minimize expected
  ROC area under a worst-case constraint is Frey's idea applied to this band, and
  is the natural next step.

## 5. A narrower band with a theorem

**Idea.** A composition band over a rounded region of the two class errors covers
at a cut if the errors *at that cut* lie in the region. Theory §12.1a calibrated
such regions with each class's maximum over the whole curve. That is where its
"about 20%" ceiling comes from, and the ceiling does not bind a local argument.

**Certificate.** Split both axes into cells. A monotone ROC visits a right/up chain
of boxes. Charge each box only for *entering* the miss region:

$$
 P(\text{miss})\le P(E_1)+\sum_k P(E_{k+1}\cap E_k^c).
$$

Consecutive boxes share a factor, so every term is a one-class crossing
probability. A dynamic program takes the worst chain. This improves on the box
union bound in path-tail §5 at every partition tried.

| Quantity at α = .05 | 50/50 | 300/300 |
|---|---:|---:|
| Quarter-disc radius, local certificate | 3.51 | 3.75 |
| M3 in the same units: classes equal / one class dominant | 4.53 / 3.20 | 4.80 / 3.40 |
| Floor for any certificate of this kind, from the diagonal curve alone | 3.18 | 3.37 |

**Area relative to M3**, quarter disc and the flatter $\ell_3$ region:

| True ROC | 50/50 disc | 50/50 $\ell_3$ | 300/300 disc | 300/300 $\ell_3$ |
|---|---:|---:|---:|---:|
| Diagonal | .92 | .94 | .86 | .89 |
| Binormal .95 | .99 | .99 | .94 | .94 |
| Binormal .99 | 1.07 | 1.05 | 1.05 | 1.00 |
| $t_2$ .99 | 1.11 | 1.08 | 1.09 | 1.03 |
| One step | 1.06 | 1.04 | 1.10 | 1.05 |

**Reading.** This is a real exact improvement on smooth curves at larger samples,
and a loss on heavy tails and steps. At α = .5 and 50 per class it is mostly wider
than M3. Realized
coverage is still about 1.000, so it does not solve calibration.

**Limits of the same certificate for the path-tail band.** It certifies $z$ = 3.82
and 4.06 at 50 and 300 per class, against 2.82 and 3.19 found by search. The
resulting band is .88–1.24 of M3's area. A box lets the corner move after the data
are seen, which no fixed curve can do. Closing this gap needs a new argument, not
a finer mesh. The product of classwise tail values along the diagonal alone has
critical $z$ = 3.50 and 3.72 at these sizes ([rate notes §7](path_tail_rate.md)),
so no certificate built on that product can do better.

**Next.** Look back further along the chain: a Monte Carlo version reached radius
3.42 at 50 per class with estimated error .045 from 2.2 million samples. Then let
the region vary with position, using Frey's area objective.

## 6. Ideas these results closed

- **Honest data-driven levels.** The plan was to take the worst level over the
  curves the data leave plausible. When the truth is the diagonal, dangerous
  staircases remain plausible: a logit-spaced one with 8 steps passes its own exact 5% test .88
  of the time at 50 per class, and those with 16–30 steps pass .47–.88 at 300. So
  honest adaptation would return almost none of the width.
- **Plug-in levels as the default.** They stay near .95 but fall to .30–.42 at
  nominal .50 on some heavy tails. The local scale gets most of the gain with a
  deterministic level.
- **Smooth-truth depth, the zero-plateau repair, floor tuning and router
  refits.** Superseded unless §9 rejects the path-tail band.
- **The Frey-optimized floor.** Its derivations remain useful for §§4–5.

## 7. Rank-likelihood e-values: a second exact route

For a fixed probability model $q$ on label paths,
$\{R:P_R(\Lambda)>\alpha q(\Lambda)\}$ is an exact confidence set. The predictive
penalty is about 1 nat with a binormal mixture. The obstacle is a certified outer
projection, and coarse versions were wider than M3. **Parked.**

## 8. Exact inversion with curve-specific levels

$\{R:T_R\ge\ell_\alpha(R)\}$ is exact at every α. The result in §6 suggests its
envelope would be close to the staircase-level band, because the dangerous curves
are rarely rejected. Compute it at 10–20 per class only to confirm that, then
close the thread.

## 9. Experiments, in order

1. **Fast local-level kernel.** Path-tail §7 gives $O(n_0+n_1)$ sums per point. The
   probe sorts every count pair and is too slow above 150 per class. Include the
   monotone majorant, ties and strict endpoints.
2. **Full main suite, paired**, from 10 to 10,000, all prevalences, both diagonal
   scales, against the hybrid and M3 on the same datasets.
   *Stop calling the diagonal level near-nominal if any cell is significantly
   below nominal. Watch Weibull and high-AUC Student-$t$.*
3. **Harder worst-case search on the local scale**, over sizes, ratios to 19:1 and
   α = .05, .2, .5, from several starting points.
   *Drop the conservative option if longer searches keep moving the level.*
4. **Optimize the level surface** for expected area (§4). *Adopt only if it beats
   $H$ by at least 3% on held-out shapes.*
5. **Exact region band:** position-dependent regions and longer look-back.
   *Stop if it cannot reach M3's width at AUC .99.*
6. **Theory.** Independently audit the two limit proofs, especially the
   uniform treatment of bends. Seek a finite-sample bound retaining the
   binomial averaging window. For concave ROCs, quantify the extra error
   from discrete calibration atoms and compare with the 1–3% critical-score
   excess seen in the search over up to six pieces.

## 10. Directions to set aside

- **A fixed trim exponent or library-fitted level map for the cloud.**
- **Router rules in AUC and class sizes as safety certificates.**
- **Choosing an exact band from the evaluation data.** It voids the theorem.
- **Automatic concavification.** It changes the estimand.
- **Label permutation for a general ROC null.** It is valid only on the diagonal.
- **Rounded class regions calibrated by global maxima.** Use the local certificate.

## 11. Decisions for the user

1. **Which claim the paper makes.** Near-nominal on regular curves is narrower and
   better calibrated. Covering every ROC costs roughly 20–55% more area and is so
   far searched, not proved.
2. **Whether the exact band matters enough to pursue §5** beyond M3.

## 12. Provenance

Everything is in [`path_tail_20261223/`](experiments/path_tail_20261223/).

- **Reusable scripts:** `path_tail_probe.py`, `worst_staircase.py`,
  `certified_level.py`.
- **Exploratory scripts:** `exploratory/`, with outputs in `exploratory/results/`.
  They are scratch quality and do not follow the repository's code style. They
  cover the region band, local levels, the main-suite check and the limits in §6.
- **Not kept:** the concave search and the 3.33 at 1,000 per class, which came from
  a fixed 30-step staircase.
