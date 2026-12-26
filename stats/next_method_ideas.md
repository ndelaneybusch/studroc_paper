# Next ROC bands: proposals and live threads

*Updated 2026-12-25, after an evidence audit, literature pass and comparator review. Earlier versions are in git. Measurements from
finished studies are in the [research record](research_record.md).*

**Where we are.** One construction, the [path-tail band](path_tail.md), now
supports four different claims. They need different levels and should not be
blurred together. The [evidence audit](../workstreams/pathtail/evidence_audit.md)
sorts the findings behind them into firm, suggestive and unknown.

**Method choice.** Pure [ELL](ell_band.md) supplies the distribution-free
finite-sample guarantee. Retain the [hybrid](hybrid_band.md#37-simulation-evidence)
as a practical option and the main empirical benchmark. At nominal 95%,
its main-suite mean coverage was 98.0–98.2% across prevalence settings
at 59–68% of KS area, under the suite's scoring convention. The
[adversarial ramp](hybrid_band.md#a-continuous-ramp-at-auc-90)
shows why the localized floor cannot guarantee all ROCs. Its frequent,
usually small misses at FPR .05 illustrate why the size of a miss also
matters. Keep these stress tests distinct from typical performance.

| Claim | Level | Status |
|---|---|---|
| **Target nominal coverage for ROCs with at most 2 inflection points** | From the hardest curve found in that class, on the local scale (§3.5) | **Candidate for recalibration.** The stored 15/15 level fails for the ideal majorant. The pilot used different events for coverage and area (§3.5). |
| **Target nominal coverage for concave ROCs, with a narrower band** | From the hardest concave curve found, then tightened by the shape (§3.6) | **Declared option, not a default.** Valid only under a monotone likelihood ratio. Needs the same recalibration |
| **Covers every ROC** | From the worst staircase found | Searched, not proved. Needs a larger cutoff, which keeps growing with $n$. The [asymptotic constant](path_tail.md) does not certify these finite levels |
| **Finite-sample theorem at a stated level** | A different band: a rounded class region with a local certificate (§5) | Proved up to floating-point error. .86–1.10 of M3's area at 300 per class |

**Recommendation.** Develop the two-inflection path-tail band as a candidate
alongside the hybrid. A change in preferred method should depend on paired
evidence for returned-band coverage, miss magnitude and area in the
intended use cases. The hybrid's known counterexamples alone cannot
establish a practical advantage for path-tail. **The diagonal level is no
longer recommended as a default.** The returned-band replay found coverage
near .937 on a binormal curve at 15/15 and .928 on a shifted $t$ at 50/50 (§3.4). Keep the staircase level as the conservative option.

**Finite check, 24 December.** A two-turn staircase gives coverage below
.94966 at the stored 15/15 local cutoff, even for the ideal monotone
majorant ([exact calculation](path_tail.md#g3-a-two-turn-counterexample-at-15-per-class)).
The [next wave](../workstreams/pathtail/README.md) recalibrates against
the returned band and tests the staircase separately.

**Theory update.** The [survival argument](path_tail.md)
derives the proposed limiting constant on both scales. Dense staircases
with proportional logit clocks attain the bound. Dense staircases that
traverse mostly one axis at a time can have negligible risk at the same
cutoff. The [concavity argument](path_tail.md) gives a
separate reason for diagonal calibration when the **population** ROC
is concave. At five per class the largest exact diagonal cutoff for
95% can still give coverage below 94.5% on a strictly concave curve
arbitrarily close to the diagonal. Keep the empirical and asymptotic
claims separate. The numerical check in §3.5 has unknown precision and is
not evidence for the limit until it is rerun. A
[lower bound on expected area](path_tail.md#96-a-lower-bound-on-expected-band-area)
for any valid rank band can now show how much width is left to gain.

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
**These are averages over each family's parameters. Read them with §3.4.**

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

These are lower bounds on the true worst case. A strong candidate from 50 per class up is
a diagonal staircase with about $.7\sqrt h$ corners equally spaced in
$2\arcsin\sqrt t$, evaluated without search ([path-tail §9](path_tail.md)).
The best number of corners is only roughly located, and the advantage over the
search is clear only at 1,000 per class.
The random-walk search had found 2.82, 3.01, 3.18 and 3.26 at 50, 150, 300 and
1,000 per class. **Widths and coverages quoted at the "worst staircase" level
elsewhere in this file used the earlier, smaller scores.**

### 3.4 Where the diagonal level fails

Archived sampled-score coverage of single curves at nominal .95,
4,000–10,000 datasets per curve. The
model curves are 42 binormal and 20 shifted-$t$ curves. The random curves have at
most two inflections and were drawn independently of any search.

| Classes | Level | Lowest of 62 model curves | Clearly below .95 | Lowest of 40 random curves | Clearly below .95 |
|---|---|---:|---:|---:|---:|
| 15/15 | Diagonal, common | .916 | 21 | .840 | 36 |
| 15/15 | Diagonal, local | .881 | 36 | .853 | 40 |
| 50/50 | Diagonal, common | .936 | 20 | .893 | 37 |
| 50/50 | Diagonal, local | .915 | 39 | .887 | 40 |
| 150/150 | Diagonal, local | .924 | 8 | .908 | 38 |
| 50/50 | **Two-inflection, local** | **.979** | 0 | **.966** | 0 |

The two-inflection level left no curve clearly below .95 at 15/15, 50/50, 90/10 or
150/150. Its lowest value was .965.

Staircases are worse still: at 50 per class the diagonal level covers .74 on five
equal steps.

**Returned-band check.** The [replay](../workstreams/pathtail/evidence_audit.md)
gave .937 [.932, .942] for the 15/15 binormal with SD ratio .2 and
AUC .65 at the local diagonal cutoff. At 50/50 none of six binormals
was clearly below .95, but the shifted $t$ with 1.1 degrees of freedom
and AUC .80 gave .928 [.919, .935]. These are pointwise 95% intervals
under the archived endpoint convention. The new wave also checks the
terminal foot of every completed graph.

### 3.5 Few-inflection classes: a claim that can be stated

**The class.** An ROC has at most $m$ inflection points when the likelihood ratio
changes direction at most $m$ times as the score increases. $m=0$ is the concave
ROC of a monotone likelihood ratio. No bound on steepness, density or tails is
needed. Even two turns can give a finite-sample failure at a searched level (Appendix G.3).

**Every curve in the main suite has at most 2 inflections, by the form of its
density ratio.** This holds for every parameter value the
[design mapping](../src/studroc_paper/datagen/roc_to_dgp.py) can produce.

| Family, as parametrized in the suite | Density ratio in the score | Inflections |
|---|---|---:|
| Equal-variance binormal; logit-normal (common σ); Weibull (common shape); opposing-skew beta | Monotone | 0 |
| Heteroscedastic Gaussian | Exponential of a quadratic | 1 |
| Bimodal negative, unit SDs | Reciprocal is a sum of two exponentials, hence convex | At most 1 |
| Student-$t$ shift | $[(\nu+x^2)/(\nu+(x-\delta)^2)]^{(\nu+1)/2}$, whose derivative has the sign of $\delta(\nu+\delta x-x^2)$ | 2 |

Only the Student-$t$ family uses the second inflection. A one-inflection class
would contain the other six. Scores with ties stay in the class of their latent
curve ([path-tail §8.1](path_tail.md)), and the continuum level is symmetric in the sample sizes. Stepping on FPR alone can break this symmetry ([path-tail §1](path_tail.md)).

A bound on the log-odds slope was tried first and rejected. Ordinary
heteroscedastic curves already reach slopes of 10.

**The level rises gradually with $m$.** Largest critical $z$ found at 50 per class,
α = .05, on fresh data:

| Largest $m$ | Diagonal | 0 | 1 | 2 | 3 | 4 | 6 | 9 | Any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local scale | 1.63 | 1.92 | 2.02 | 2.12 | 2.18 | 2.21 | 2.27 | 2.40 | 2.43 |
| Common scale | 2.09 | 2.22 | 2.31 | 2.48 | 2.57 | 2.68 | 2.76 | 2.80 | 2.84 |

This corrects an earlier claim that concave curves need only 1–3% more than the
diagonal. On the common scale the excess is about 6%, and on the local scale 18%.

**Uncertainty in that comparison.** At 50/50 a fresh 40,000-path check
of stored candidates gave local values 2.054 [2.034, 2.087] for two turns
and 2.001 [1.985, 2.035] for one. These intervals refer to individual
curves. The apparent gap of .053 is comparable to variation between
search seeds. Neither comparison resolves the gap between class extrema.

**Paired results on the main suite**, α = .05. The families were not used to set
the levels. Area is relative to the hybrid on the same datasets.

| Classes | Datasets | Hybrid coverage | Two-inflection coverage | Area | Area, AUC > .95 | M3 area |
|---|---:|---:|---:|---:|---:|---:|
| 15/15 | 5,599 | .990 | .996 | .82 | .73 | 1.06 |
| 50/50 | 5,599 | .986 | .989 | .88 | .73 | 1.29 |
| 90/10 | 5,599 | .982 | .990 | .92 | .81 | 1.16 |
| 150/150 | 2,799 | .982 | .983 | .94 | .86 | 1.42 |
| 270/30 | 2,799 | .979 | .986 | .97 | .89 | 1.28 |

The pilot reports smaller area in every design. No area standard errors
were saved. Even on its own metrics the paired coverage differences at
50/50 and 150/150 are unresolved in the [audit](../workstreams/pathtail/evidence_audit.md). Its coverage column scores
sampled $H$, while area uses the returned hull and hybrid coverage uses
interior knots with tolerance. These figures cannot establish coverage
dominance for the returned band. The [wave plan](../workstreams/pathtail/README.md)
uses the same returned edges for coverage and area.

**Does coverage converge to nominal?** For concave curves the
[concavity note](path_tail.md) proposes a proof that the diagonal's
cutoff is asymptotically least favourable. Coverage of the hardest stored curve
at the diagonal's common-scale cutoff, chosen on half the data and scored on the
other half:

| Per class | 15 | 50 | 150 | 400 | 1,000 | 3,000 |
|---|---:|---:|---:|---:|---:|---:|
| At most 0 inflections | .916 | .936 | .935 | .949 | .951 | .950 |
| At most 2 inflections | .785 | .874 | .905 | .930 | .942 | .943 |

- **Precision unknown.** The archive omits the sample size. Each estimate
  uses half the curve draws. No onset of convergence can be inferred.
  Wave N repeats this comparison with saved counts and independent scoring.
- [Path-tail §8 and Appendix F.6](path_tail.md) argue for a common
  asymptotic limit at each fixed turn count. Uniformity of the proof
  across moving bends remains an audit item. The table cannot verify it.
- **What the correction is made of.** [Path-tail §8.5](path_tail.md) counts sharp
  corners. At 50 per class the whole diagonal costs about one sharp test on the
  local scale, a concave curve can add two more at its ends, and each inflection
  adds about half a test. The two-inflection level then follows from the
  diagonal's as $\beta_2\approx\alpha/(\alpha/\beta_{\rm diag}+1.9)$, which reproduces
  the searched scores at the other four designs within .04 in $z$ at α = .05.
  This discrepancy is comparable to uncertainty in the searched targets.
  The constant differs at α = .2 and .5. A claim over the full proposed panel rests on
  a [one-sided test on every holdout](path_tail.md#95-calibrating-on-a-finite-panel).
  [§9.6](path_tail.md#96-a-lower-bound-on-expected-band-area) also gives
  a way to bound the room left for width optimization.

**Limits of this evidence.**

- The search has three slopes per arc and gives lower bounds on the class worst
  case. The stored curves were optimized at 300 per class or below, so the last
  two columns above may be optimistic.
- The levels used are the searched scores, slightly above the fresh ones. They
  exist for five designs at α = .05 only. At 50 per class, the searched
  two-inflection scores are 1.50 at α = .2 and .88 at α = .5, against 1.12 and .65
  for the diagonal.
- Inflections finer than the data can resolve cannot be ruled out. The class is an
  assumption, not something a dataset confirms. [Path-tail §9.7](path_tail.md#97-what-a-concave-declaration-buys)
  proves this for rank-based rules.

### 3.6 A declared concave ROC

**What it buys.** If the ROC is known to be concave, only concave curves that fit
inside the band matter, and the band can be cut down to them. Every concave truth
the band covered stays covered. The lower edge becomes its least concave majorant
and the upper edge has a closed form
([path-tail §9.7](path_tail.md#97-what-a-concave-declaration-buys)). The idea is
standard for other problems. **No published band for a concave ROC was found**
([literature §H.6](literature_references.md)).

**How much.** Share of step area removed at a fixed cutoff, equal-variance binormal
truths. Rows at 15 and 50 use the stored concave cutoff, the rest $z$ = 2.19.
Standard errors are at most .006.

| Per class | AUC .80 | AUC .95 | AUC .99 | Datasets |
|---:|---:|---:|---:|---:|
| 15 | .217 | .221 | .300 | 200 |
| 50 | .103 | .153 | .276 | 200 |
| 150 | .067 | .105 | .239 | 60 |
| 500 | .040 | .067 | .174 | 60 |
| 1,500 | .030 | .044 | .120 | 16 |

- **It is a small-sample and high-AUC gain.** It fades with $n$ on these curves.
  Straight stretches, low AUC and tied scores may behave differently and are untested.
- **It fits four of the seven suite families** (§3.5) and is wrong for the other three.
- **It cannot be switched on by the data.** See §6.
- **Concavity tests do not make it safe.** At 50 per class the Beare–Moon test
  rejects gross violations 87–98% of the time and mild ones 11–17%.
- **One inflection earns nothing by this route.** The measured saving was at most
  .13% on 15 datasets at 15 per class.

## 4. Local levels: the main improvement

**Idea.** Near the ends only one class matters, so the logarithmic corner penalty
disappears there. A common level still charges it everywhere, which is why the
staircase-calibrated band was wide at high AUC. Replace each tail value by its
sharp pointwise null probability,

$$
 H_U(t,r)=P_{t,r}(B_U\le A_U),
$$

where $B_U$ is the smallest score any curve through $(t,r)$ can produce
([path-tail §§2 and 4](path_tail.md)). A common level for $H$ is a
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

**Calibration.** Family averages with the diagonal's local level, which §3.4 shows
are not safe curve by curve:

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
  of path-tail §4 and Appendix G.1 and be recalibrated with it.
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
critical $z$ = 3.50 and 3.72 at these sizes ([path-tail §9](path_tail.md)),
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
  nominal .50 on some heavy tails.
- **The diagonal level as the default.** It undercovers ordinary curves at small and
  moderate samples (§3.4).
- **Hybrid refinements deferred during the path-tail comparison.**
  Retain the current hybrid in evaluations. On routed development draws
  record the recalibrated parent area alongside the hybrid area for the
  [Frey saving bound](frey_ell_plan.md#maximum-saving-from-changing-the-floor).
  The bound helps decide whether the likely gains justify more work
  on the floor. The zero-plateau repair may help where such plateaus
  matter. Smooth-truth depth and router refits
  would need fresh evaluation of the complete procedure.
- **A runtime switch to a concave band.** Under a declared concave class the
  lower edge can be raised to its least concave majorant at no cost in coverage,
  and projecting both edges narrows the band (§3.6). Choosing that band from the data
  fails. At 50 per class the rule "use the concave band unless it is empty" took
  the concave band on 97–100% of datasets from non-concave curves and covered
  .00–.02 of unequal-variance binormal curves, .19 of a shifted $t_2$ and .14 of a
  concave curve with one dent
  ([probe](../workstreams/pathtail/router_probe.txt)). For a continuum lower edge constrained
  above the diagonal near zero, [§9.7](path_tail.md#97-what-a-concave-declaration-buys)
  proves a switch probability at most α under any concave truth if the rule
  controls error at α over the one-turn class. The stepped probe has a
  different lower edge and is separate empirical evidence. The
  concave band remains a declared option under a monotone likelihood ratio. It
  is a model assumption and not part of the distribution-free claim.

## 7. Rank-likelihood e-values: a second exact route

For a fixed probability model $q$ on label paths,
$\{R:P_R(\Lambda)>\alpha q(\Lambda)\}$ is an exact confidence set. The predictive
penalty is about 1 nat with a binormal mixture. The obstacle is a certified outer
projection, and coarse versions were wider than M3. **Parked.**

## 8. Exact inversion with curve-specific levels

$\{R:T_R\ge\ell_\alpha(R)\}$ is exact at every α. The result in §6 suggests its
envelope would be close to the staircase-level band, because the dangerous curves
are rarely rejected. A check at 10–20 per class could tell us whether that
prediction holds and where the envelope loses width.

## 9. Promising experiments

The [runner's guide](../workstreams/pathtail/README.md) describes what the pilots
could teach us. Choose the order by asking which results would change the next
decision. [Worked recipes](../workstreams/pathtail/recipes.md)
give a default protocol for each stage. Thresholds below are prompts to look closer.
Read each one from an interval, and save every result with its counts and seed.

1. **Harden the two-inflection level.** Search with more slopes per arc, several
   starts and direct optimization at 300–3,000 per class, for α = .05, .2, .5 and
   ratios to 19:1. Fit a smooth level table in $(n_0,n_1,\alpha)$, trying the form
   "diagonal level plus a fixed number of sharp tests" of path-tail §8.5 first.
   Continued gains from richer searches may be evidence against a stable table.
   They could also point to an overlooked family of curves worth studying.
2. **Validate curve by curve on new shapes.** One design uses a one-sided
   99% lower limit above .94 on each curve, with 10,000 datasets each and
   curves from families not used so far. This checks a .94 floor at
   nominal .95. The fitted surface also faces a nominal all-pass test
   on its own frozen panel. See [the recipes](../workstreams/pathtail/recipes.md)
   for all levels and scheduled looks.
3. **Full main suite, paired**, from 10 to 10,000, with ties and strict endpoints,
   including the high-AUC Student-$t$ region the router accepts above 10,000.
4. **Consider a Rust kernel if throughput matters.** The compiled prototype evaluates a dataset at 300
   per class in about .06 ms using 14 threads. Include the monotone majorant of
   path-tail §4 and Appendix G.1.
5. **Theory.** Audit both limit proofs, including the extension to a fixed number
   of inflections, especially the uniform treatment of bends. Then seek a
   finite-sample bound for the class, which has at most a few sharp corners.
6. **Optimize the level surface** for expected area (§4). At two-inflection levels
   the raw scale is only 2–4% narrower than the local one up to AUC .8 and 5–16%
   wider at .95–.99 in the archived comparison. The smaller differences
   are within search uncertainty. At 15/15 the lower bound in path-tail §9.6
   can help price further tuning on the chosen panel. A 3% gain over $H$
   on held-out shapes would be encouraging. Smaller gains at high AUC may
   matter more than a larger average improvement near the diagonal.
7. **Exact region band.** Try position-dependent regions and longer look-back.
   M3’s width at AUC .99 is a useful early benchmark. If the gap persists,
   check for advantages elsewhere before investing in a larger search.
8. **Concave option** (§3.6). Step area by AUC on the four concave families up to 500
   per class, one design at 1,500, and contrasts at low AUC and with ties. Report
   coverage on the three non-concave families as the cost of a wrong declaration.

## 10. Directions to set aside

- **A fixed trim exponent or library-fitted level map for the cloud.**
- **Router rules in AUC and class sizes as safety certificates.**
- **Choosing an exact band from the evaluation data.** It voids the theorem.
- **Automatic concavification.** It changes the estimand. Tightening a band under a
  concavity assumption the user declares in advance is different (§3.6).
- **Label permutation for a general ROC null.** It is valid only on the diagonal.
- **Rounded class regions calibrated by global maxima.** Use the local certificate.

## 11. Decisions for the user

1. **Which class the paper declares.** Two inflections covers the suite's families.
   Four would add a margin for mixtures. One covers six of the seven families. The
   price of each step is small and poorly resolved: searched scores at 50 per class are
   2.02, 2.12 and 2.21 for one, two and four, and the fresh gap between one and two
   is about .05.
2. **Whether to offer the unrestricted level as well**, as a conservative option.
3. **Whether the exact band matters enough to pursue §5** beyond M3.
4. **Whether to offer the concave band as a declared option** (§3.6). It would have to be
   chosen before seeing the data and labelled as a model assumption.
5. **How to word the coverage claim.** The curve-by-curve gate supports "at least .94"
   at nominal .95: a curve with true coverage .945 passes one check 41% of the time.
   Only the fitted surface is also tested at nominal, on its own panel.

## 12. Provenance

Section 3.5 and the table in §3.4 are in
[`path_tail_inflection_20261223/`](experiments/path_tail_inflection_20261223/). The
inflection counts of the suite's families are derived in §3.5, not simulated.
Everything else is in [`path_tail_20261223/`](experiments/path_tail_20261223/).

- **Reusable scripts:** `path_tail_probe.py`, `worst_staircase.py`,
  `certified_level.py`.
- **Exploratory scripts:** `exploratory/`, with outputs in `exploratory/results/`.
  They are scratch quality and do not follow the repository's code style. They
  cover the region band, local levels, the main-suite check and the limits in §6.
- **Not kept:** the concave search and the 3.33 at 1,000 per class, which came from
  a fixed 30-step staircase.
