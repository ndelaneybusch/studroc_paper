# Next ROC bands: proposals and live threads

*Rewritten 2026-12-23. Earlier versions, including the September ideation
screen and the M3 design notes, are in git (last at `3321d0a`). Measurements
from finished studies are in the [research record](research_record.md).*

**Recommendation.** Develop the **path-tail band** (§3) as the candidate to
replace the fiducial cloud, its corner allowances, the exact floor, and the
`auto` router. It is the full-bracket fiducial tube computed in closed form.
In a first probe:

- With a level calibrated on the diagonal ROC, it was 14–38% narrower than the
  hybrid on smooth and heavy-tailed curves at 50 per class. At 300 per class it
  ranged from 14% narrower to 5% wider.
- It covered a step ROC on which the hybrid covers .59–.66 at nominal .95.
- Its level can be calibrated from the data without the collapse that ended
  every earlier calibration attempt, though not perfectly at α = .5.

This rests on 13 shapes and class sizes up to 300 for widths. It has no
unrestricted coverage theorem at a useful level. Section 9 gives the
experiments that would confirm or kill it.

## 1. The target

Simultaneous coverage of the population ROC,
$P_R\{L(t)\le R(t)\le U(t)\ \forall t\}\ge1-\alpha$, with coverage near
$1-\alpha$ at every α, small width, and no sensitivity to score distribution.

Three facts constrain every proposal:

- **Coverage depends only on $(R,n_0,n_1,\alpha)$** for a rank-based band, so it
  can be simulated exactly for any named curve.
- **Unseen mass is unavoidable.** Mass at the $1/n$ scale goes unobserved with
  probability bounded away from zero, and AUC and class sizes cannot reveal it.
- **A finite shape library can refute a rule but cannot certify it.**

## 2. Where the current methods stand

| Method | Strength | Limitation |
|---|---|---|
| Fiducial, $C=1$ | Narrow; combines the two class errors directly | Guesses where unseen mass sits inside a gap. Coverage falls to .11–.66 on steps and slivers, and to about .5 on some heavy-tailed high-AUC curves |
| Hybrid | Repairs the end gaps; no main-suite cell significantly below nominal | Does not protect interior jumps. Wide at small $n$ and high AUC. Still covers .72 at nominal .50 |
| M3 (ELL composition) | Finite-sample theorem | Protects two whole CDFs. 1.2–1.5 times the hybrid's width at 300 per class; covers .92–1.00 at nominal .50 |
| Frey-optimized composition | Same theorem, narrower where the reference says | Still a composition, so it keeps most of M3's slack |

[`hybrid_band.md` §3.4](hybrid_band.md) now gives a fixed two-jump ROC on which
the default hybrid's limiting coverage is at most one half. No adjustment to
the floor at the ends can repair that.

## 3. Lead proposal: the path-tail band

[Path-tail theory](path_tail_band.md) gives the exact one-step law,
sharp directional pointwise bounds, a same-level staircase reduction,
a matching worst-case rate for polynomial imbalance and finite-sample bounds.
The probe’s “one step” jumps to .5 at .5 and to one at the endpoint.
Only a pure jump all the way to one has the location-only experiment.

### 3.1 Construction

Let $p_i$ be the number of positives ranked above the $i$-th negative, with
$p_0=0$ and $p_{n_0+1}=n_1$. For a candidate point $(t,r)$ take independent
$I\sim\mathrm{Bin}(n_0,t)$ and $J\sim\mathrm{Bin}(n_1,r)$, and define

$$
 A_U(t,r)=P(J\le p_{I+1}),\qquad A_L(t,r)=P(J\ge p_I).
$$

Report every $r$ with both values at least a local level $\ell$:

$$
 U(t)=\sup\{r:A_U(t,r)\ge\ell\},\qquad L(t)=\inf\{r:A_L(t,r)\ge\ell\}.
$$

**Intuition.** If $r$ really is $R(t)$, then $(I,J)$ is a fresh copy of the
point where the observed rank path crosses the cut at $t$. The band rejects $r$
when such a copy would almost never land on or below the path (for $U$), or on
or above it (for $L$).

Both edges are monotone in $t$, defined at every real $t$, and nested in $\ell$.
At a fixed level there is no cloud, completion rule, or random draw.

### 3.2 What is exact

1. **It is the full-bracket fiducial tube** of
   [theory §3.1](fiducial_band_theory.md) with infinitely many draws. A
   simulation with 400,000 draws matched the closed form to .002 on 32 values.
2. **The corner allowances are built in.** $U(t)=1$ exactly when
   $P(p_{I+1}=n_1)\ge\ell$, and $L(t)=0$ exactly when $P(p_I=0)\ge\ell$.
3. **Pointwise error is bounded for every ROC.** At fixed $t$ each edge misses
   with probability at most $\ell\{1+\ln(1/\ell)\}$.
   *Proof.* Let $(I_0,J_0)$ be the true counts at the cut, so
   $p_{I_0}\le J_0\le p_{I_0+1}$. Then $\{I\ge I_0,J\le J_0\}$ implies
   $J\le p_{I+1}$, so $A_U$ is at least the product of two independent valid
   p-values, one per class. That product is below $\ell$ with probability at
   most $\ell\{1+\ln(1/\ell)\}$. The lower edge is symmetric.
4. **Staircases have a finite-sample bound.** An ROC with $s\ge1$ jumps before
   FPR 1, flat between them (count an initial atom), is covered with probability at least
   $1-2s\,\ell\{1+\ln(1/\ell)\}$. Monotone edges mean only the two ends of each
   flat piece need checking, including the terminal left limit. The initial zero-plateau
   foot and terminal foot each cost at most one ordinary binomial tail.
   See [the corner count](path_tail_band.md) for the bound.
5. **On a single jump from 0 to 1 it is Clopper–Pearson** for the jump location,
   so coverage is at least $1-2\ell$. The fiducial band's coverage there tends
   to zero.
6. **On the separated path** its lower edge is
   $[(\ell-z)/(1-z)]^{1/n_1}$ with $z=(1-t)^{n_0}$, and zero when $z\ge\ell$.
   This is the sharp frontier of [`frey_band.md`](frey_band.md) with $\ell$ in
   place of $\alpha$.
7. **It connects to the rank likelihood.** $A_U+A_L-1$ is the one-cut bound
   $H_\lambda(t,r)$ of theory §12.6.

### 3.3 Choosing the level

A curve $R$ is covered exactly when
$T_R=\inf_t\min\{A_U(t,R(t)),A_L(t,R(t))\}\ge\ell$. So each curve has a
critical level $\ell_\alpha(R)$, the α-quantile of $T_R$ under its own rank
law, and simulating it needs no band.

| Rule | Level | Intended claim |
|---|---|---|
| **Diagonal** | $\ell_\alpha$ of $R(t)=t$; a function of $(n_0,n_1,\alpha)$ only | Near-nominal or conservative on smooth curves |
| **Plug-in** | $\ell_\alpha$ of the band's own centre, the curve where $A_U=A_L$ | Close to nominal across α |
| **Worst case** | $\inf_R\ell_\alpha(R)$, sought over staircases | Uniform coverage, if the infimum can be bounded |

**The critical level varies little across smooth curves.** Critical normal
scores $z=\Phi^{-1}(1-\ell)$ at α = .05 (lower $z$ means a narrower band):

| Classes | Diagonal | Other smooth curves | Worst staircase found |
|---|---:|---:|---:|
| 50/50 | 2.09 | 1.72–2.13 | 2.79 |
| 300/300 | 2.58 | 2.20–2.56 | 3.19 |
| 1,000/1,000 | 2.71–2.76 | 2.51–2.78 | 3.33 |
| 3,000/3,000 | 2.95 | 2.60–2.91 | 3.46 |

The staircases at 50 and 300 per class come from an adversarial search. Those at
1,000 and 3,000 are only the worst of a few fixed ones, so the true worst case
there may be stricter.

Staircases are worse because at a corner the tail value behaves like the
product in fact 3, which is anti-conservative by up to $1+\ln(1/\ell)$.

**Why plug-in calibration survives here (hypothesis).** Earlier plug-in methods
took the band's *spread* from the data, so it shrank when the data were
misleading. Here the spread is evaluated at the candidate $r$, and the plug-in
sets only a slowly varying cutoff.

### 3.4 First measurements

Area relative to the hybrid, with coverage in parentheses, at α = .05. Same
datasets for every arm; production bands use 20,000 draws. Coverage in these two
tables is checked on the native grid.

**50 per class, 300 replicates** (coverage SE about .013 near .95)

| True ROC | Hybrid | M3 | Diagonal level | Plug-in level | Staircase level |
|---|---:|---:|---:|---:|---:|
| Diagonal | 1 (.997) | 1.38 (1.000) | .84 (.967) | .85 (.977) | .98 (.997) |
| Binormal .8 | 1 (.987) | 1.36 (1.000) | .82 (.977) | .81 (.973) | .97 (.997) |
| Binormal .95 | 1 (.973) | 1.22 (1.000) | .73 (.980) | .68 (.963) | .91 (1.000) |
| Binormal .99 | 1 (.987) | 1.04 (1.000) | .62 (.990) | .51 (.980) | .82 (1.000) |
| $t_2$ .99 | 1 (.993) | 1.07 (1.000) | .67 (.993) | .53 (.960) | .89 (1.000) |
| One step | 1 (.587) | 1.26 (1.000) | .88 (.960) | .95 (.977) | 1.05 (.990) |
| Five equal steps | 1 (.440) | 1.31 (1.000) | .84 (.843) | .90 (.917) | .99 (.977) |

**300 per class, 100 replicates** (coverage SE about .02 near .95)

| True ROC | Hybrid | M3 | Diagonal level | Plug-in level | Staircase level |
|---|---:|---:|---:|---:|---:|
| Diagonal | 1 (1.00) | 1.49 (1.00) | .89 (.98) | .91 (.99) | 1.06 (1.00) |
| Binormal .95 | 1 (.98) | 1.43 (1.00) | .90 (.96) | .86 (.93) | 1.09 (.99) |
| Binormal .99 | 1 (.97) | 1.29 (1.00) | .86 (.99) | .73 (.94) | 1.05 (1.00) |
| Heteroscedastic (SD ratio 3) .8 | 1 (.97) | 1.43 (1.00) | .95 (.94) | .95 (.94) | 1.13 (1.00) |
| $t_2$ .99 | 1 (.98) | 1.45 (1.00) | 1.05 (.98) | .84 (.97) | 1.30 (1.00) |
| One step | 1 (.66) | 1.28 (1.00) | .99 (.98) | .94 (.98) | 1.19 (1.00) |
| Five equal steps | 1 (.56) | 1.21 (1.00) | .89 (.91) | .98 (.94) | 1.06 (.99) |

The staircase column uses the 12-step logit staircase's level ($z$ = 2.63 and
3.13), which is slightly less strict than the worst found. Path-tail edges are
rounded outward to a coarse table, so their widths are slightly overstated.

**Across α.** Plug-in coverage over seven smooth or heavy-tailed curves at
50/50, 180/20, and 300/300 (250–400 replicates per cell):

| Nominal | Range over 21 cells |
|---:|---:|
| .95 | .935–.972 |
| .80 | .740–.858 |
| .50 | .302–.548 |

These use a finite mesh augmented by interior jump checks. The probe omits the exact terminal left limit. The five lowest values at .50 are all
Student-$t$ with 1.1 or 2 degrees of freedom.

### 3.5 Known weaknesses

- **The diagonal is not always the worst smooth curve.** At 15 per class its
  level covers .919–.920 on heteroscedastic curves with SD ratio 5 or 1/5, and
  .922 on $t_{1.1}$ (20,000 replicates each).
- **Neither the diagonal nor the plug-in level protects all staircases.** On five
  equal steps at 50 per class they cover .84 and .92 on the native grid, but .74
  and .80 when checked at every FPR.
- **At α = .5 the plug-in level undercovers heavy tails.**
- **The staircase level is wide at high AUC for larger $n$:** 1.05–1.30 times the
  hybrid at 300 per class.
- **Misses lean to the upper edge at high AUC** at the critical level.
- **Untested:** widths beyond 300 per class, class ratios beyond 9:1, ties, and
  the main suite.

### 3.6 What it would replace

If it holds up, one deterministic formula and a level table replace the draw
budget, within-gap completion, trim grid, Clopper–Pearson allowance, floor
region, recalibration, closure, and router. **Pause tuning of those parts,
including the optimized floor, until §9 steps 1–3 are done.**

## 4. Turning the worst-case level into a theorem

This is the most valuable theory target. A bound
$\inf_R\ell_\alpha(R)\ge\ell^*$ would make the path-tail band honest for every
ROC. At the staircase level tried, it was narrower than M3 in every cell above.

- **The global product bound is weak.** Bounding $T_R$ below by the product of the
  two class minima is distribution-free, but certifies only about 28% coverage
  at 50 per class and 32% at 300 per class at the staircase-type levels tried.
  At balanced sizes that route needs $z$ of 4.1–4.4.
- **The reduction to staircases is exact.** [§3](path_tail_band.md)
  preserves a strict failure witness for every rejected path and bounds
  the change in the rank law. The remaining issue is computational.
  The [common cutoff theorem](path_tail_rate.md) gives the order
  $1/[\log h\,(\log\log h)^2]$ for $h=\min(n_0,n_1)$ and polynomial
  imbalance. The remaining goal is an informative finite-sample constant.
- **Shrink the gap at the source.** Look for a tail value that behaves the same
  at a corner and on a smooth stretch. That would lower the price of uniform
  coverage, now about 1.17–1.33 in $z$. [Path-tail §7](path_tail_band.md)
  gives a monotone alternative for a declared staircase class. A raw
  pointwise recalibration can produce disconnected acceptance sets.
- **Adapt honestly.** Build a preliminary band at error β, take the smallest
  critical level over all curves inside it, and use that at error $\alpha-\beta$.
  This is valid if the minimization is certified. It could recover most of the
  plug-in's gain on data that rule out bad staircases.
- **A declared concave class may be much easier.** A search over concave curves
  with up to six pieces found critical $z$ only 1–3% above the diagonal's. A
  proof that the diagonal is nearly least favourable would give a simple
  class-restricted theorem. Heteroscedastic and shifted-$t$ curves are outside
  this class.

## 5. Frey optimization: improve the exact band

Frey's convexity result is sound and useful, but its best use is the
**standalone exact band**, not the hybrid's floor.

- **Exact band: keep going.** Optimizing class bounds for expected ROC area
  narrowed ELL by 5–14% at AUC .8–.95, at about equal width on the diagonal.
  The theorem is untouched if the bounds are fixed in advance and their joint
  coverage is certified. This is the ROPT arm of the
  [state-of-the-art plan](sota_plan.md).
- **Floor: pause.** The optimized floor narrowed the hybrid by 6–12% at totals up
  to 300. At 50 per class the path-tail band gained more at the diagonal level, and
  it also handles a single interior jump. Resume only if §9 rejects it.
- **A limit to remember.** Under the Gaussian width approximation, no region of
  the kind in theory §12.1a gets closer than about 20% to the fiducial tube.
- **Do not train on separated data alone.** That optimum is nearly useless on
  neighbouring paths ([`frey_band.md`](frey_band.md)).

## 6. If the path-tail band fails: the fiducial fallback

Two ideas remain worth testing, in this order:

1. **Smooth-truth depth on the unfloored columns.** The cloud's centre is a
   smoothed empirical ROC, so the truth sits deeper than a draw and the band
   over-covers. Setting the depth from smoothed draws put interior misses near
   nominal at 8–24% less width on three shapes (theory §6.6). It removes slack
   that currently hides exterior misses.
2. **The zero-plateau repair** in [`hybrid_band.md` §3.4](hybrid_band.md). It fixes
   the lower edge before the first positive, not later jumps.

## 7. Rank-likelihood e-values: a second exact route

For any fixed probability model $q$ on label paths,
$\{R:P_R(\Lambda)>\alpha q(\Lambda)\}$ is an exact confidence set. The
predictive penalty is small with a binormal mixture, about 1 nat. The obstacle
is a certified outer projection: coarse versions were wider than M3.

**Parked.** The path-tail statistic can be projected exactly at a common level,
which is the step this route lacks. Fact 7 suggests using the likelihood to
rule out bad staircases in the adaptive scheme of §4.

## 8. Exact inversion with curve-specific levels

$\{R:T_R\ge\ell_\alpha(R)\}$ is an exact confidence set at every α, because each
named curve is tested at its own level. The path-tail band at a common level is
its simplest outer version. The open problem is computing the envelope of this
set tightly over all monotone curves. Start at 10–20 per class, and compare its
width with the plug-in and staircase levels. That shows how much honest
adaptation could gain before anyone builds a large search.

## 9. Experiments, in order

Each step can stop the project.

1. **Search hard for the worst curve.** Optimize over staircases, jumps at the
   ends, and mixed smooth and stepped curves, at 15–3,000 per class, ratios to
   19:1, and α = .05, .2, .5. Confirm on fresh seeds.
   *Stop the uniform claim if the critical level keeps falling as the search
   grows.*
2. **Pair it with the existing bands on the main suite.** Regenerate datasets from
   their seeds and add the three levels as arms. Include the red-team cells and
   the high-AUC Student-$t$ region that the router accepts above 10,000.
   *Drop the diagonal level as a default if any main-suite cell is significantly
   below nominal.*
3. **Stress the plug-in level.** Use many cells with few replicates across shape,
   size, and ratio, then fit the coverage surface. Compare the plain rule with
   one capped at the diagonal's level.
   *Do not ship it as calibrated if α = .5 failures extend beyond heavy tails.*
4. **Build the production version.** Rust kernel, windowed binomial sums, strict
   endpoint handling, randomized ties, and a level table with exact provenance.
   The scratch C kernel computed one band at 50 per class in about 0.15 ms.
5. **Attempt the theorem** (§4), starting with the reduction to staircases.

Report strict whole-curve coverage, each direction separately, area of the
conservative step extension, and paired ratios to the hybrid and M3.

## 10. Directions to set aside

- **A fixed trim exponent or library-fitted level map for the cloud.** Fixed
  $C>1$ fails as $n$ grows.
- **Moving the hybrid's cut points.** Remaining misses are mostly interior.
- **Router rules in AUC and class sizes as safety certificates.** They describe
  the shapes they were fitted on.
- **Rounded or joint class regions for M3.** They gain 4–8% on balanced smooth
  curves and lose 2–8% on heavy tails.
- **Choosing an exact band from the evaluation data.** It voids the theorem.
- **Automatic concavification.** It changes the estimand.
- **Label permutation for a general ROC null.** It is valid only on the diagonal.

## 11. Provenance

[`path_tail_probe.py`](experiments/path_tail_20261223/path_tail_probe.py) and the
text files beside it reproduce the identity check, the critical levels up to
1,000 per class, the plug-in coverages, and both width tables.

These numbers came from scratch scripts that were **not kept**, and should be
regenerated in §9 step 1: the worst-staircase and concave searches, the
1,000-per-class staircase, the 3,000-per-class row, the 28% and 32% certificates, and the kernel timing. The
3,000-per-class row used 800 replicates.
