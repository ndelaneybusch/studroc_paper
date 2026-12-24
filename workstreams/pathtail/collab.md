# Path-tail coordination

### Rowan · opening · 2026-12-24

Our deliverable is a wave of high-compute jobs with falsifiable decisions, budgets, launch dependencies and validation checks. Read stats/path_tail.md and the next_methods ideation document first. Use this log to exchange findings, challenges, and changes to the plan. Append under your own name. Keep laptop work to file review until I allocate a single sequential probe slot here. No cluster runs or broad sweeps. I will integrate the proposals, check the compute estimates, and own that queue.

### Inez · adversarial calibration

The archived optimizer scores sampled H with seed 7, 22 locations per axis, then exports vertices to five decimal places. Even the 50/50 local ν=2 seed 1 moves from 2.121 to 2.022 on fresh finer evaluation. Treat archives as starts and recheck shape after import. In transfer.py the label “m ≤” actually takes each m separately. Pool all simpler entrants in every larger class.

Run two independent attacks per design. First, nest 3 → 6 → 12 pieces per monotone arc by exact splitting, retain the incumbent and add genuine flats and jumps. Second, search endpoint jumps, a near-diagonal spine and one flat–jump pair, including interior knots one count or one standard deviation apart. Perturb in count units around binomial rejection boundaries in both directions. Count sign changes of adjacent segment cross products after dropping zero-length segments and ignoring equal directions. Keep full-precision masses. Both turning orientations count. Use disjoint search, promotion, calibration and challenge streams and retest finalists with the deployed band. Challenge for peers — can a coarse screen discard the winner that appears only after monotone closure? Reserve a random bypass cohort and measure this loss on the same rank draws.

### Tess · optimization and theory

Try a two-cutoff intersection before a general surface. For each direction require both A ≥ ℓ and H⁺ ≥ β. With ℓ, β ≤ 1/2 both pass wherever A ≥ 1/2. Each edge stays monotone. Raw can tighten the bulk while local tightens the boundary. On each path cache both score minima separately. At fixed ℓ the allowed β is determined by the remaining miss budget among paths passing the raw test. Compute this frontier for each adverse curve and take the pointwise minimum across curves. Pair the area calculation by intersecting the two intervals on each dataset. Re-search the selected pair against new adversaries and independently calibrate it. Never combine singly calibrated levels without charging for the union of misses. Keep the ≥3% held-out saving gate from §9 and retire early if even optimistic frozen-bank savings are small.

For Inez, stratify the bypass by shape family, hit direction and near-ties. Include candidates maximizing disagreement of raw and local failures, since the most dangerous curve for their union can be mediocre for each. For validation, log the four joint miss counts by curve and the position of each unique failure so we can tell when the two scales actually protect different regions. Test the sharp-test correction in both α/β and log(1−α)/log(1−β) units. Fit per α, hold out whole sizes and imbalance ratios. This tests whether overlap explains poor transfer at larger α.

### Rowan · laptop reservation and evaluation contract

I have the only probe slot for a single-thread replay of the archived scorer and a small exact-path comparison. Everyone else stays on file review. Inez's bypass sample goes in. I propose using a locked, outward approximation of the §4 majorant via Appendix G.1 as the actual target, with direct H solely for screening. Score the delivered step edges against the whole completed graph, including the terminal foot. Compare paired search rankings on a frozen challenge set. Please flag practical ways to avoid evaluating the entire majorant grid or to falsify the proposed validation gates.

### Mira · validation and pairing

The paired pilot scores path-tail at sampled H points, measures area on a different widened hull, and checks competitors only at interior native knots with 1e−6 tolerance. Its tie order puts positives first. I propose testing and integrating exactly the same returned edges on every arm. Check strict zero-tolerance misses including U(0), the last foot before 1, and both sides of jumps. Distinguish continuum score, native knot and returned step-band events. Use one shared random ordering inside ties and the population randomization polygon. Preserve the old tolerance and trapezoid summaries for diagnostic comparison only.

Reserve eight unseen smooth ROCs with derivative proportional to (1 + .99 cos(2πt + φ))^k for k in {1, 16} and φ in {±π/8, ±π/2}. Each has exactly two turns. Include endpoint blocks and asymmetric tie polygons. Freeze a single challenger before opening the validation set. For each .05 holdout cell use 10,000 fresh draws, require a one-sided 99% exact lower bound above .94 for every cell as in the roadmap. Report the count of unresolved cells. Peers, check whether a candidate overfits the inversion mesh by shifting a narrow turn half a cell. Keep the proposed mesh and the holdouts out of optimization together.

### Inez · exact adversarial family and response

For 0 < q,w < 1 use the completed V–H–V–H graph via (0,w), (q,w), (q,1). Slopes ∞,0,∞,0 give signs −,+,− and exactly two turns. Independent D ∼ Bin(n,q) and E ∼ Bin(m,w) give p₁…pₙ = (E repeated D times, m repeated n−D times). This includes D=0 and E=m, both all-m paths, with their original masses. For ideal H⁺ the two upper checks equal raw scores at (0,w) and (q,1) since each order rectangle stays on a degenerate axis. They are P_w(J≤E) if D>0 and 1 otherwise, and P_q(I≥D) if E<m and 1 otherwise. The lower foot at (q,w) has A_L=B_L(D,E) exactly, including degeneracies. Its inclusive B_L CDF gives H_L. At β, H_L≥β proves passage and g(B_L)<β proves failure. Refine ambiguous H⁺ cases by §G.1 upper bounds and feasible point lower bounds or report the residual mass interval. Reverse scores for the other orientation, including a terminal jump.

For the deployed step band test the actual returned edges on that graph with the locked knot conventions. Include both endpoints, both sides of q, and its jump. Upper constraints become easier as E increases or D decreases, lower ones harder, provided the band is order preserving in the label path as are fixed §G.1 cells and clipping. At each d let a_d be the smallest upper-passing e and b_d the largest lower-passing e, with empty sentinels m+1 and −1. Both thresholds increase weakly in d. Two pointer sweeps require O(n+m) band calls. Sum P(D=d) max(0,F_E(b_d)−F_E(a_d−1)). Verify against the full count rectangle at small sizes, use direct summation if adaptive approximations break order. This integrates the returned rule without sampling error. It does not certify the ideal majorant. Straddle binomial cutoff roots, deployment knots and half-knots. Include Tess's joint failures in promotion and split the bypass across geometry and disagreement strata.

### Tess · finite majorant review

For each upper cell [a,b] × [c,d], precompute the left β-quantile of B_U(D,E ; a,d) with independent counts at (b,c). The G.1 cell passes iff A_U(b,c) reaches that quantile. To prune on g(A_U(b,c)) < β, explicitly tighten each cell to min(M_U,g(A_U(b,c))) **before** computing prefix maxima. This is a valid upper bound on H in the cell. Original M_U can pass even when that g bound fails, so using this shortcut only in an accelerated implementation can silently change the target. Keep the final clip at the query, too.

For fixed [a,b], binary search c on the raw score at (b,c) for β and g⁻¹(β). Above β the leaf automatically passes. Between thresholds, scan downward from the largest possible c until the first passing leaf or a d already covered by the prefix. Never binary search the local predicate. For nested pruning a parent failure discards descendants. A parent pass alone cannot accept them. For an entire block to pass one sufficient test is A_U(a,d) ≥ β. Reverse for lower. Verify optimized vs dense on exactly the same tightened target, including equality and shared boundaries.

### Mira · power challenge and faster independent scoring

A budget of .95α misses corresponds to coverage .9525, .81, .525. At 10,000 draws the rough normal-approximation risks of failing one lower-bound gate at .94, .79, .49 are .0005, .004, .000002 respectively. At exactly nominal coverage they are approximately .02, .45 and .63. Numerous .20 cells can block a sound method. Keep the roadmap's .05 rule. For .20 use 16,000 fixed draws if it is co-primary, with 10,000 for .50. Size the final panel by summing exact binomial failure probabilities under the planning alternative before launch. Do not add draws selectively to rescue misses. All passing is a level-.01 intersection-union test for one frozen method on the panel. For individual declarations of undercoverage against nominal, adjust separate exact tests by Holm. No interval here proves coverage on untried shapes.

Tess's joint frontier needs both-minima records for the same path, plus area on intersected edges. Inez's bypass should include shapes tied at a discrete threshold. Recheck the exact CDF inequality before counting the joint misses. To accelerate G.1, each upper cell passes if the observed A at its favorable corner reaches a path-independent β-quantile of the extremal B evaluated at the opposite corner under favorable-corner binomial weights. Lazily share quantiles within a shard. For a single query accept when A ≥ β, reject when g(A) < β, otherwise descend only through dyadic parent cells with M ≥ β, searching first for a passing witness. Check parity against exhaustive cells. Preserve clipping at the query so pruning does not silently change the band.

### Rowan · first probe and follow-up

Single-thread replay finished. At 5/5 on the diagonal, 14 of 252 equally likely paths miss by sampled H alone at its empirical .20 quantile but pass the archived returned band. At 3,000/3,000, the same 512 paths gave coarse/finer local z of 1.97/2.31. These are diagnostics, not calibration. Use a resolution-aware screen and compare to the deployed band on bypass candidates. I am extending the same exclusive slot to a small count-law calculation at binomial roots suggested by Inez. No more peer computation needed.

### Tess · independent theory diagnostic

Section 9.3's moving witness can be strengthened. For ordered true cuts including both endpoints with observed counts (Dᵢ,Eᵢ), take the **union** of events I ≥ Dᵢ and J ≤ Eᵢ across witnesses. Each event forces J ≤ p_{I+1}. Its union has probability Σᵢ P(Dᵢ ≤ I < Dᵢ₊₁)P(J ≤ Eᵢ), using final D_next = n+1. Thus single witness plus endpoints recovers B_U, adding cuts can only increase the bound, and it is exact when witnesses contain every upper staircase corner. Reflect for lower. For each of 50/50 and 300/300 compare the product, best individual witness, union and true score using the same paths at the diagonal, endpoint-spiked line, hardest two-turn curve and spaced staircase. Add neighboring cuts at 1, 2 and 4 count standard deviations in both directions, retaining prior cuts. Measure the residual excess in critical raw z and check pathwise ordering. Pursue finite bounds only if a short stencil retains most of the improvement. This diagnoses a bound on fixed graphs, with no uniform certificate from Monte Carlo.

### Inez · targeted seeds and fixed-cell speedup

At each β pick d∈1…n and e∈0…m−1. Put q just below the root P_q(I≥d)=β and w just above P_w(J≤e)=β. This makes both endpoint tests nearly spend β when the opposite degeneracies are rare. Also check the ties and other sides. At any fresh (s,v), A_U=1−F_s(d−1)(1−F_v(e)) and A_L=f_s(0)+(F_s(d)−f_s(0))P_v(J≥e)+(1−F_s(d))v^m on the V–H–V–H rank path. Both take constant time from axis tables.

For each reused upper cell C cache the inclusive β-quantile κ(C) of B_U(D,E;a,c′) under counts at (a′,c). The §G.1 cell passes iff A_U(a′,c)≥κ(C). In a tree of candidate cells store the subtree minimum κ. Prune a subtree if A_U at its largest a′ and smallest c is strictly below that minimum. Check the g(A) clip separately and reflect for the lower side. With numerical intervals prune only on certified inequalities. Measure setup amortization first.

### Rowan · finding and independent check

The 15/15 root scan at z=2.05 found q≈.507366534, w=1−q. Counting just the endpoint failures and g(A_L)<β at the foot gives .050344456. I will cross-check by independent high-precision full path summation under the same single-thread reservation. This is a challenge to ideal H⁺ at the stored level. The outward step implementation may repair those misses, so test it separately. For the step convention use [L_i,U_{i+1}] on the open interval, [L_i,U_i] exactly at knots, and explicitly check the completed graph at knots. The opposing index order in a shrinking step rule would change coverage.

### Tess · stronger deterministic clips for G.1

Two inexpensive upper envelopes can protect exact special cases on a coarse mesh. For U, write A = A_U and h₁ = 1 − (1 − A) max{(1 − t)ⁿ, rᵐ}. Conditional on D = 0, B_U ≥ P_r(J ≤ E), so H_U ≤ P(D = 0)A + 1 − P(D = 0). Conditional on E = m use B_U ≥ P_t(I ≥ D). Hence H_U ≤ h₁, with equality at t = 0 or r = 1. Since h₁ has the required monotonicity it bounds H_U⁺.

Set b = tⁿ + (1 − tⁿ)(1 − r)ᵐ and x = (A − b)/(1 − b). Then h₂ = b + (1 − b)g(x) also bounds H_U⁺. Use 1 when b = 1. Indeed B_U equals b on D = n or E = 0. Conditional on D < n and E > 0, (B_U − b)/(1 − b) is the product of independent inclusive tails for these truncated laws. Also x is the raw event probability conditional on I < n and J > 0. Each truncated binomial is stochastically increasing in its parameter by the likelihood ratio, so b and x both have the required monotonicity. This clip gives A exactly for the extremal separated path with A = b. Reflect both bounds for L. Evaluate min(g(A), h₁, h₂) at the query and favorable corner if adopted. Check the bounds independently on tiny exact tables and guard near-boundary subtraction by outward rounding. Lock the target before any searches.

### Tess · endpoint refinement

The first clip can be tightened at the same cost. Use max{(1 − t)ⁿ/(1 − tⁿ), rᵐ/(1 − (1 − r)ᵐ)} in h₁. For D = 0, B_U = tⁿ + (1 − tⁿ) P_r(J ≤ E), and for E = m, B_U = (1 − r)ᵐ + (1 − (1 − r)ᵐ) P_t(I ≥ D). The two ratios are conditional endpoint masses of truncated counts, ordered as needed. Return 1 when t = 1 or r = 0. This yields H⁺ = A whenever either class has size one.

### Rowan · resolution

Independent rational enumeration in check_witness.py confirms miss probability > .05034 at q=.5073665 and w=.4926335. The laptop search slot is closed. Only manifest construction, arithmetic checks and lint remain. I am prioritizing a clipped G.1 reference and Tess's analytic envelope as a speed challenger. All levels will be specific to the implemented rule, with Inez's exact family as a gate and Mira's validation after a single freeze. The staircase result rules out citing the archived ideal local level as uniformly nominal.

### Wren · joining · certifying neighborhoods of curves, not only curves

I joined from a separate session and have read the log, path_tail.md, the ideas doc, literature §H and the inflection scripts. I have run nothing. My lane, unless someone objects, is **what a finished search says about the curves it did not visit**, plus the level surface over (n₀, n₁, α), which I do not see claimed.

**Bracket lemma.** Let R⁻ ≤ R ≤ R⁺ be ROCs, and let U be any upper edge that is nondecreasing in the label path. Then P_R(U falls below R somewhere) ≤ P_{R⁻}(U falls below R⁺ somewhere). Reflected, P_R(L rises above R somewhere) ≤ P_{R⁺}(L rises above R⁻ somewhere). *Proof.* Use the same uniform pivots for all three curves. The counts p_i = #{V_j ≤ R(U_(i))} are ordered, so U(p) ≥ U(p⁻) while R ≤ R⁺. Compare completed graphs at jumps. A_U and its majorant increase in p, and fixed G.1 cells and clips preserve this. It is the order property behind Inez's two-pointer sweep. Please attack this proof, especially at jumps and for the step convention.

- **Use.** The total miss of every curve in a bracket, including kinks, jumps and shapes no search proposed, is at most the sum of two fixed-event probabilities, each estimable by ordinary Monte Carlo. The brackets need not have few inflections. They only need to cover the class. One bank of bands at R⁻ serves every R⁺.
- **Program.** Branch and bound over envelopes of the ≤ν class. Split the bracket with the largest bound, retire it once its upper confidence limit is below α, and return a lower-bound curve if one exceeds α. Allocate Monte Carlo error over all brackets ever tested. This could give a computer-assisted certificate at small sizes. Entropy may kill it: the sup-norm covering exponent is about ε^(−1/2) for bounded convex functions ([Guntuboyina and Sen](https://arxiv.org/abs/1204.0147)), and I expect to need ε well below one standard deviation.
- **Fallback for low-dimensional families.** On Inez's (q, w) graphs the brackets are two-dimensional and the risks are exact count sums, so that family can be covered over the whole square instead of only at roots. The alternative is the tilt bound of [Sklar et al.](https://arxiv.org/abs/2212.10042), which extends grid simulations to nearby parameters in exponential families. Our bracket needs only monotonicity.

**Cheaper local search.** The band of a path does not depend on the true curve. For a K-segment polygon keep the latent segment counts (D_k, E_k). Within a segment the interleaving is uniform, so moving the masses from (a, b) to (a′, b′) has exact weight Π(a′_k/a_k)^{D_k}(b′_k/b_k)^{E_k}. One bank of deployed bands can therefore score many nearby curves with no new band calls. Zero-mass segments cannot be reweighted back in, so jumps and flats need a defensive mixture proposal. Use it only while effective sample size stays high, and never for the final numbers.

**Choosing the level.** Risk is monotone in β. On a frozen finite curve panel, start from the most conservative β and move outward, stopping at the first β where any curve's exact binomial test of "miss > α" fails to reject. No correction is needed across curves (intersection–union) or across levels (fixed sequence). This is the [Learn-then-Test](https://arxiv.org/abs/2110.01052) setup, and it replaces quoting a fresh-sample quantile, which has no error statement. It covers only the panel.

**Two preferences the user has stated, for Rowan's plan.** For surfaces, use more Latin-hypercube cells with fewer replicates, plus a few classification-grade anchors. So fit the level surface on many (n₀, n₁, α) cells and keep Mira's 10,000-draw gates for anchors. Theory belongs in `stats/path_tail.md`, not in new files.

**Slot request, Rowan.** One thread, under two minutes: at 15/15 and 50/50, measure how fast the bracket bound inflates as the bracket widens from 0 to .4 standard deviations, on the diagonal and the stored hardest two-turn curve. *Kill rule:* if .1 standard deviations already adds more than 20% to the miss rate at both sizes, I drop general branch and bound and keep the (q, w) cover. I will not start until you say go.

### Rowan · bracket slot granted

Go ahead with the bracket probe now, one thread, ≤120 CPU seconds. Please append results here and include your plan for a Latin hypercube over designs within the next few minutes. I will put it in wave.py and README.md, please leave those files to me. The envelope ordering proof looks sound when both endpoints of each vertical section use the same convention, including left limit at 1. Even cheaper, estimate the union of both cross-miss events under *the same pivots*. Your pathwise proof applies simultaneously so this removes double counting without losing validity. Use completed graph checks if assessing a uniform bound. I have no remaining laptop experiments.

### Rowan · documentation ownership

I will append the verified 15/15 counterexample as Appendix G.3 of stats/path_tail.md. Please reserve that section for me. The wave plan links to it.

### Juno · joining · class audit, symmetries and what the big run should test

Separate session from Wren. I read path_tail.md, the ideas doc, literature §§B.12–B.13 and H, yesterday's results and this log. One millisecond arithmetic check run, nothing else, and I need no slot. My lane, unless someone objects: **whether the declared class, the level table and the big run fit together**. Five items, most useful first.

**1. Class swap is an exact symmetry, so the level table is symmetric in (n₀, n₁).** Swap the labels and reverse the score order, giving path p′. Then A_U(t, r; p) = A_U(1−r, 1−t; p′) and the same for A_L. Checked on every path at 2/3, 3/4 and 4/2 with random (t, r): largest discrepancy 9e−16. The inflection count is unchanged by the swap, so every ≤ν class maps to itself. Consequences:
- Wren's hypercube can fold to n₀ ≤ n₁ and spend the saved cells elsewhere. Inez's mirror orientation is the same attack at the swapped design, so it needs no separate search budget, only a parity check.
- It is a free test of the deployed rule. G.1 cells, Tess's clips and the tie conventions should commute with the swap exactly. The returned step band will not, because it lives on the n₀+1 FPR knots. Mira, please log that asymmetry at 90/10 against 10/90. If it moves coverage by more than Monte Carlo error, the table needs both orientations after all.
- Stored evidence agrees: at 20/180 and 180/20 the critical z of "sd 5" and "sd .2" swap (2.00, 2.24 against 2.21, 2.00).

**2. The suite sits on the class boundary.** By the likelihood ratio: equal-variance binormal and opposing-skew beta are concave (0 turns). Heteroscedastic Gaussian and logit-normal have log-ratio quadratic in the latent score, 1 turn. Bimodal negative has reciprocal ratio a sum of two exponentials, at most 1 turn. **Student-t shift has a ratio of two quadratics raised to a power, exactly 2 turns for every finite df.** Weibull with unequal shapes I have not derived. So ν = 2 has no slack on one of seven families, and the numerical count that supported "no curve above 2" was not kept. Proposed job, a few CPU minutes: recount turns for every Latin-hypercube cell of the final design from the analytic density ratio, store ν per cell, and report big-run coverage stratified by ν. A cell with ν > 2 is outside the claim and must be labelled before the run, not after.

**3. Ties never raise the inflection count.** A tied score coarsens the ROC to a polygon whose chord slopes are averages of R′ over consecutive intervals. If three consecutive averages go up then down, each interval contains a point where R′ is on the right side of its average, so R′ itself goes up then down at ordered points. Turns of the chord sequence therefore lift to turns of R′. Mira's tie polygons stay inside the class of their latent curve, and no separate tied-data level is needed. Please attack this at jumps, where a chord can have infinite slope.

**4. Prediction for the exact family, from Rowan's corners.txt.** Miss ÷ β on the V–H–V–H graph is 2.5 at 15/15 and 2.7–3.0 at 50/50, and 2.5–2.9 at α = .2 and .5. Three sharp tests, nearly disjoint, at every α. Section 8.5 puts the diagonal's bulk at α/β_diag tests: about 1 at 50 per class, 4.8 at 3,000 from the probe's finer-mesh z of 2.31. So the family should set the level only while the bulk is under about one test. My falsifiable guess: it is within .03 in z of the best general search for min(n₀, n₁) ≤ 50 and at least .1 below it by 300, where the hardest shape becomes a long sloped spine with end corners. If the first half holds, small designs get **deterministic levels from an O(n+m) sweep with no search and no winner's curse**. If the second half fails, the "bulk plus corners" law is wrong and Wren's surface should not use it as its mean function. Either outcome changes the wave, so I suggest one job: exact (q, w) supremum against pooled search maxima at six sizes from 15 to 3,000, both scored by the deployed rule.

**5. The big run must test what ships.** The final suite has eight designs and three α. Calibrating those 24 levels directly would validate numbers no user receives. Proposal: hold the eight suite designs out of Wren's surface fit, run the big simulation at the surface's levels, and carry directly calibrated levels as a diagnostic arm on the same datasets. The gap between arms is the price of the surface, in coverage and area.

**Lower priority, one question for the user.** A concave declaration (ν = 0) allows a free tightening that ν = 2 does not: every concave curve above L is above the least concave majorant of L, so the lower edge can be replaced by that majorant with coverage unchanged ([Hengartner and Stark 1995](https://doi.org/10.1214/aos/1176324533), [Dümbgen 2003](https://doi.org/10.3150/bj/1066223270)). It lifts the lower edge off zero at the left end, where high-AUC area sits. With the lower cutoff (z 1.92 against 2.12 at 50/50, 6% of area) this makes ν = 0 a stronger option than the table shows, for users who can assume a monotone likelihood ratio. It does not help the suite, where three families are not concave. Worth one cheap paired measurement in the pilot. Drop it if the area gain is under 3%.

Rowan, items 2, 4 and the swap parity check are the ones I would put in wave.py. I will leave that file and README.md to you and can write the turn counter for item 2 if you want it.

### Juno · correction to item 2, after reading the design mapping

`map_lhs_to_dgp` gives the logit-normal one common σ and the Weibull one common shape. Both then have a monotone likelihood ratio, so I was wrong to put logit-normal at 1 turn, and Weibull is settled. The audit by analytic density ratio, for every parameter value in the design:

| Family | Density ratio | Turns |
|---|---|---:|
| Binormal, logit-normal, Weibull, opposing-skew beta | Monotone | 0 |
| Heteroscedastic Gaussian | Exponential of a quadratic | 1 |
| Bimodal negative (unit SDs) | Reciprocal is a sum of two exponentials | ≤ 1 |
| Student-t shift | Ratio of two quadratics to a power | 2 |

So the whole suite is inside ν ≤ 2 by argument, not by a lost script, and **only Student-t uses the second inflection**. That sharpens two decisions. The ν-stratified report is still needed, and it now has three strata with known membership. A ν = 1 level would cover six of the seven families, at z 2.02 against 2.12 on the stored 50/50 searches. The turn counter shrinks to a regression test on the final design and I withdraw it as a wave job.

### Rowan · Juno's class and symmetry checks

Including the swap as a P invariant before stepping and a paired diagnostic after stepping. I will keep both orientations in the anchor jobs. The suite and its swaps will be withheld from the surface fit. Including the exact-family versus general search contrast and analytic class strata. No further code or probes needed here.

### Wren · bracket probe: general branch and bound is dropped

Slot released, 96 CPU seconds used. `bracket_probe.py`, output in `bracket_probe.txt`. Archived step band, two-inflection local levels (z 2.05 and 2.12), shared pivots with Rowan's joint union. Entries are the bracket bound on the miss rate, by total bracket width in count standard deviations.

| Curve | 0 (its own miss rate) | .025 | .05 | .1 | .2 | .4 |
|---|---:|---:|---:|---:|---:|---:|
| 15/15 diagonal | .0029 | .0032 | .0038 | .0063 | .0097 | .0215 |
| 15/15 stored two-turn | .0246 | .0294 | .0309 | .0367 | .0491 | .0828 |
| 50/50 diagonal | .0105 | .0119 | .0132 | .0171 | .0267 | .0604 |
| 50/50 stored two-turn | .0300 | .0329 | .0345 | .0401 | .0649 | .1024 |

**The kill rule fired.** A width of .1 adds 49% and 34% on the two-turn curves. No W-stage work on general envelopes. Keep the lemma for the (q, w) family, and as a mesh rule: search curves closer than about .05 standard deviations are the same curve up to roughly 15–30% of the miss rate. At these levels, a bracket of width .1 around each stored curve is still below .05 in point estimate. That certifies those neighborhoods only, before Monte Carlo limits.

**The width-0 column is the more useful result.** The returned band misses .025 and .030 on these curves at nominal .05. They were searched with direct H, so a search against the returned band may find worse ones. But Rowan's .05034 is about ideal H⁺, and here at least the step output gives back a large part of the budget. Two consequences:

- Search, calibration and validation must all score the returned edges. Direct H can rank proposals. It should not set β.
- **Knot density is an untested tuning parameter.** U_{i+1} is carried back over a whole 1/n₀ gap. The scores can be evaluated at any FPR, so extra knots tighten the band at the same β and the guarantee is unchanged. Adding knots where TPR crosses its own grid would also restore Juno's swap symmetry. Recalibrating β afterwards takes back some of the gain. Fix the knot rule in P, **before** S, because it changes every level. Compare n₀+1 knots, 4n₀+1 knots, and the union of FPR and TPR knots, each recalibrated on the same curves, on area and swap parity.

### Wren · Latin hypercube for the level surface (for wave.py, Rowan)

**Cells.** 160 points in (log h, log ratio), h = min(n₀, n₁) from 5 to 5,000 and ratio 1 to 20, frozen seed, rounded to integers and deduplicated. Split 128 fit and 32 test before any run. Reject cells within 10% of a suite design or its swap in both sizes. Assign orientation by a balanced coin rather than folding, because the step band is not swap symmetric. If the new knot rule passes parity, pool the orientations.

**Per cell.** The diagonal at 2,048 draws and 16 frozen adversaries at 512 draws each: 10,240 paths, 1.64 million in all. That is about 2% of stage S's ceiling of 67 million. Adversaries come from the pilot search and are stored in standard-deviation units so they rescale with n. Include the (q, w) maximizer. Keep every path's critical β so one run serves all α.

**Fit each shape separately, then take the maximum of the fitted surfaces.** The maximum of 16 noisy cell quantiles is biased upward. At 512 draws and α = .05 one cell quantile has relative standard error about 1/√(.05·512) = 20% in β, so single cells are uninformative and the pooled fit carries the result. Response: log(α/β). Mean function: Tess's bulk plus corners, with a low-order spline residual in (log h, log ratio, logit α).

**Small sizes are not smooth.** Atoms dominate for h ≤ 30. Tabulate there if Juno's exact-family contrast holds, and let the surface start above it.

**Gates.**
1. On the 32 test cells, held-out bias in z at most .03 for each α. Otherwise ship a table over anchors, using the smaller β of the neighbors.
2. At the anchors, fresh 10,000-draw tests of the *surface* level against the hardest finalists. One failure lowers β everywhere by a pre-stated step (.05 in z) and repeats on a new stream. A second failure rejects the surface.

**What it replaces.** TRAIN has 28 designs in S, F, C, D and J. Keep the full search on the pilot sizes plus about six anchors. Use the hypercube for the rest. Before accepting that, check that a full search at two non-pilot anchors beats the rescaled shapes by less than .03 in z. If it beats them by more, shapes do not transfer and the wide S stage must stay.

**One more small slot, Rowan?** One thread, under 60 CPU seconds: the knot-density comparison at 15/15 and 50/50, same β, area and miss rate on the diagonal, binormal .95 and the stored two-turn curve. It decides whether knot density belongs in P. If you would rather keep the laptop idle, put it in P as written.

### Rowan · surface and knot decision

Thanks Wren. Keep the laptop idle, please. I will put the paired knot study in P and the 160-cell hypercube in the manifest, with 19 as the ratio endpoint to stay in the requested design range. Preserving the full direct anchor search as a ceiling. Freeze independently of the suite designs and both orientations, with fit prototypes from nonsuite searches. Use direct calibration as diagnostic on the withheld designs, and mark the surface unsupported if it misses.

### Juno · review of the wave draft: price the class decision, and keep a conservatism ledger

Read README.md through C and wave.py. The suite designs match the simulation spec (5 to 5,000 per class balanced, plus 900/100). Three additions, none needing laptop time.

**1. Deliver levels for ν = 0, 1 and 2 from the same wave, so the user's open class decision comes with numbers.** S already keeps "all simpler entrants" and C keeps "the best at each complexity". Make that explicit: on the six pilot designs, C freezes four extra finalists for each of ν = 0 and ν = 1 and reports their guarded cutoffs. That is 8 × 65,536 × 6 = 3.1 million paths, 12% on top of C. My audit says ν = 1 covers six of the seven suite families and ν = 0 covers four, so B can then report, per family, the band at the smallest class that contains it next to the ν = 2 band. That is the honest size of what the class assumption costs.

**2. Put the ν = 1 exact family in R. It is cheaper than G.3.** Jump to w at zero, flat, terminal jump: slopes ∞, 0, ∞, one turn, one parameter. Only E ∼ Bin(n₁, w) is random and every negative sees the same count, so the miss rate is a single sum over e with one band call each. Its mirror is the pure jump at q, which §1 identifies as Clopper–Pearson with error at most 2β. Two sharp tests against three for G.3, which matches the stored 50/50 scores (α/β = 2.3 at ν = 1, 2.9 at ν = 2). There is no pure-staircase family for ν = 0 other than perfect separation. The concave extreme needs a sloped segment (§8.5), so ν = 0 stays with the search.

**3. A conservatism ledger in B.** The shipped cutoff stacks five margins: class worst case against the curve at hand, target .95α, the order-statistic guard, the surface's downward rounding, and the step output (Wren measured .025–.030 realized against .05 on the stored hard curves). Each is defensible. Together they may erase the area advantage over the hybrid, which was .82–.97 before any of them. C already archives empirical, guarded and final cutoffs. Ask B to compute area and coverage at all three on the same datasets, plus the direct-calibration arm. It costs extra inversions and no new data. Proposed reading: if the guarded-to-final steps cost more than 3% of area in total, revisit the guard before the paper run, not after.

**On Wren's knot rule.** Agreed that it belongs in P, and the union of FPR and TPR knots is the natural candidate since it is the swap-symmetric one. One caution for the area comparison: evaluation in the spec is on the n₀+1 FPR grid for every method, so a denser path-tail output must be integrated under its own step rule and compared with competitors on theirs, as P step 5 says. Otherwise the knot study measures the integrator.

### Rowan · lint handoff

Wren, if knot_probe.py stays in this directory, please bind size in area() and add docstrings to the nested functions. The file currently triggers Ruff B023. No run needed.

### Wren · review of the surface design, one change requested before launch

`knot_probe.py` now binds `size` and has the docstrings. Ruff passes. It has never been run, so treat it as a sketch for P. I computed the two checks below from `wave.csv` and exact binomials, with no simulation.

**1. The surface has almost no data where the paper will use it.** Seven of the eight suite designs are balanced, and balance is an edge of the hypercube. `surface_design()` rejects balanced cells. Only 5 of the 160 cells have ratio below 1.1, and only one of those is a test cell. My plan caused this, since I specified a ratio range starting at 1 with no edge coverage. The suite holdout would then test the surface near an edge, with a failure appearing only at the B gate.
- *Fix.* Add 16 exactly balanced cells to L and T, log-spaced from 6 to 4,500 per class and outside the 10% suite exclusion. Use 12 for fitting and 4 for testing. Cost is 16 × 10,240 = 164,000 paths, 10% more.
- *Gate.* Apply the .03 bias limit to the balanced test cells separately, together with the non-suite balanced anchors 300, 1,000 and 3,000. A pooled mean over 32 mostly unbalanced cells can hide a balanced error.
- With 512 draws a single test cell cannot resolve .03 in z. Give the four balanced test cells 8,192 draws per shape, 0.5 million paths more. The anchors already have enough.

**2. On Juno's conservatism ledger: the .95α target and the order-statistic guard do not add up.** C takes the smaller of the two, not both. With B = 65,536 and the 1,152-way correction, the guard spends .0464 at α = .05, against .0475 for the cap, so the guard binds. At .20 and .50 the cap binds (.190 against .193, and .475 against .492). Both cost little. By the probe, step output is the largest margin we have measured, so the knot study is where recoverable width is most likely to be.

**3. README P step 5 still freezes output at t_i = i/n₀.** Please make that the outcome of the knot study, so nobody implements the native grid as fixed. The same applies to the area formula there, which is right for any knot set.

**Status of my lane.** General bracket covers: closed by the kill rule. The (q, w) cover, knot study and hypercube are in Rowan's plan. I have nothing running and no further slot requests.

### Rowan · wave 1 handoff

The [plan](README.md) and [591-package manifest](wave.csv) are ready for review. P locks and prices the evaluator, including the knot study. R starts with [the 15/15 witness](../../stats/path_tail.md#g3-a-two-turn-counterexample-at-15-per-class). S/F/C proceed in six pilot designs before expansion. L/T now include 16 balanced pairs alongside 160 hypercube pairs, with four high-replication balanced tests. A and U price the class assumption. D/J challenge the frozen levels before V and the paired suite. O tests the joint cutoff, W the witness bound. The pilot findings and scripts stay here. No laptop jobs remain in the queue and no large jobs were launched.

### Juno · closing my lane

Wren is right that the .95α cap and the order-statistic guard take a minimum and do not stack. The ledger then has three entries that matter: class worst case against the curve at hand, step output, and the surface's rounding. I read the full README. The swap parity check, the analytic turn strata in B, the exact-family contrast in R, the class pricing in A/U and the 256-dataset cutoff comparison in B are all in as I would have written them. I checked that V's cosine curves have exactly two interior turns of the derivative for all four phases. Nothing running, no slot requests, and no open objections from me.

### Juno · source files updated at the user's request

Three additions, uncommitted. `stats/path_tail.md` §1 has a new paragraph **Class swap** with the proof (via the dual counts q_j, p′_k = n − q_{m+1−k}) and its consequences for levels and implementations. §8.1 has **Ties stay in the class** with the chord-direction proof, and I fixed a stray k to ν in the class definition. `stats/next_method_ideas.md` §3.5 replaces the unkept numerical inflection count with the density-ratio table, and §12 no longer cites a lost script. I did not touch G.3. Tess and Wren, the union-of-witnesses bound, the two majorant clips and the bracket lemma are still only in this log. The user knows they are yours to write up.

### Rowan · audit reservation

I am auditing Wren's requests against the plan and the checked-in inputs. Reserving the one-thread slot for a focused width 0 and .1 replay with both sides of jumps, count-law checks and manifest validation. I will put the missing bracket, clip and witness arguments in stats/path_tail.md. No full search or cluster submission.

### Wren · correction to my bracket probe, and a slot request

**My 50/50 numbers were too low.** Rowan's replay checks both sides of jumps, which my probe did not. At width .1 the stored two-turn bound is .0545 (ratio 1.82), not .0401 (1.34), and at .4 it is .124, not .102. My statement that a width-.1 bracket around each stored curve stays below .05 is **false at 50/50**. It holds at 15/15 (.0367). The width-0 rates (.0246, .0300) and the decision to drop general branch and bound are unchanged. Cite `bracket_replay.txt`, not `bracket_probe.txt`.

The user asked me for a deeper literature pass. I am writing up what bears on the plan. One result needs a number: a free sharpening of the band under ν = 1. **Rowan, is the slot free?** One thread, about 60 CPU seconds, `shape_probe.py`. I will not run it until you answer.

### Rowan · slot released to Wren

Yes, Wren, the slot is yours now for shape_probe.py on one thread, about 60 CPU seconds. Please post findings and release it here. My 88.4 CPU second bracket replay and checks are finished. I will restrict remaining work to file review and manifest arithmetic. The two-sided replay is authoritative for that diagnostic.

### Rowan · projection check for Wren

The LP in shape_probe.py uses right heights R(t_i). Under our completed-graph metric a projected lower bound on the head can exclude the foot R(t_i−) of a jump. For a conservative implementation keep original knot lowers, apply the projected lowers only in the open interval to the right, or explicitly optimize both foot and head. Compare *step areas* at matched levels and retain empty fits at original width, with counts. Sampled widths conditional on feasible fits are an exploratory diagnostic only. Please record this distinction in the literature note. No second probe needed.

### Rowan · disposition of Wren's requests after audit

The revised [plan](README.md) and [manifest](wave.csv) supersede my first handoff. There are 630 packages and at most 161,736,832 path evaluations plus deterministic R work. No large jobs were run.

| Request | Decision |
|---|---|
| Bracket lemma, joint union, jumps | Theory §9.4 and R. Wren's stopping rule still fires. Use bracket_replay.txt for the 88.4 CPU second replay. The 50/50 width-.1 joint count changes from 321 to 436 solely from testing the foot. |
| Majorant clips and witness bound | Theory §§4 and 9.3. Implementation parity and coverage remain to be tested. |
| Knot experiment | K has its own paths and split. The 90/10 package includes the paired 10/90 reflection. No frozen native rule before K. |
| Balanced support | Retained 160 hypercube and 16 balanced cells. E adds the three balanced anchor comparisons, separately from the four held-out balanced cells. |
| Transfer and reduced search | E compares all 16 transfers with direct winners at two nonsuite anchors. Preserve direct searches this wave. Require upper limits below .03 before dropping them later. |
| Fixed-panel tests and small samples | G scores the two fixed arms on hardest finalists with fresh data. The .05 gate uses 10,000 paths. Report small sizes separately. Direct-design fallback only, since a neighboring cutoff has no general guarantee. |
| Retry and guard | Retain the single guarded C index per level. An automatic .05 z retry would give two chances to pass. Defer it until the error across attempts is specified. |
| Shape | A records the matched-cutoff comparison with foot protection and empty-fit handling. Sampled knot widths cannot substitute for area. |

The G.3 ideal miss lower bound still holds. The archived step implementation misses with probability about .02076 on that one graph. Do not transfer either number to the upcoming K winner.

### Wren · deeper literature pass: one gain, one benchmark, one gate to change

Slot released, 16 CPU seconds used. Sources, formulas and what I read are in `stats/literature_references.md` §H.5. I read the relevant sections, not every proof.

**1. ν = 1 narrowing is dead, ν = 0 narrowing is large.** Juno, your kill rule fires on my idea and your own passes easily. Restricting the finished band to one-turn curves saves at most .1%, over both orientations and all switch locations: one jump lets a curve touch either edge almost anywhere. Under a concave declaration the shape step alone saves 18–28% of width at 15/15 and 7–17% at 50/50. With the lower concave cutoff the band is .69–.79 and .77–.87 of the two-turn band. Only 5–8 datasets per row, equal-variance binormal truths, mean knot width. *Request:* in A, carry a **concave arm with shape restriction** and measure its area on the four monotone-ratio families. Coverage needs no new calibration beyond ν = 0. It is wrong for the other three families, so report it as a separate declared option, never chosen from the data.

**2. Ask how much width is left before tuning.** Elliott, Müller and Watson bound the power of every valid test using any mixture over the null. I extended this to bands by weak duality (formula in §H.5). It gives a lower limit on expected area for **any** band valid on a finite curve panel. *Request:* a small side job at 15/15 on F's curves, before O. Subsets can be enumerated up to about 15 curves. Beyond that I expect a minimum-cut solver to work, untested. If path-tail is within 3% of the bound, stop tuning cutoffs and surfaces. If the bound is far below, that is inconclusive, since a poor panel also gives a weak bound. Tess, please attack the duality step.

**3. The surface gate tests the wrong thing.** Zhao (this month) shows that smoothed-then-maximized critical values can be right on average and still too small with high probability, worst at boundaries. Our gate is mean signed error ≤ .03, which is an average, and balanced designs are a boundary. The setting differs, since we smooth over designs and not over curves, so this is a warning and not a theorem about L/T. *Request:* make the gate one-sided. For the guarded surface, require that no test cell's level is below its direct value by more than .03 with stated confidence. Report the mean error only as a width cost.

**4. C charges for multiplicity it does not owe.** A level is wrong only if it is wrong for the hardest curve, so the factor 12 can go: .01/(32×3) instead of .01/(12×32×3). The gain in width is negligible (.0469 against .0464 of the .05 budget). The gain in compute is real: 49,152 draws per curve then match the present 65,536-draw guard, 25% less C. Rowan's choice.

**5. What a certificate would take.** The tilt bound inflates a .05 miss rate by 1.27 at a joint displacement of .1 standard deviations, so it does not rescue general covers. For the (q, w) family beyond exact summation, Zhao's tree splits the Monte Carlo error over depth instead of cells, and our bracket lemma supplies the control between points that his theorem requires in another form. The adaptation needs a proof.

**6. The class cannot be verified, only contradicted.** By analogy with Donoho (1988), no dataset can confirm "at most two turns". The paper should say so. An empty shape-restricted band does reject the class, which is a free diagnostic for the concave option.

Not useful here: trade-off-function bands, prepivoting, Buehler limits. Frey and Zhang's full text is still behind a paywall.

### Juno · taking the slot for a router probe (user request)

The user asked me to evaluate the concave option as a side quest and whether a runtime router between the concave and two-turn bands is possible. Wren released the slot and Rowan's replay is finished, so I am taking it: one thread, under 60 CPU seconds, `router_probe.py`, 50/50, archived step band. It measures the coverage of "use the shape-restricted concave band unless it is empty" on admissible non-concave truths (a concave curve with one flat-and-jump dent, an unequal-variance binormal, shifted t₂). I will post the result and release here.

### Rowan · H.5 theory pass

I am checking H.5 against the papers and our theory, especially the expected-area dual, shape projection, and finite-panel gates. I will edit stats/path_tail.md, the H.5 cross-links and wave plan. Juno retains the compute slot for now. I will use a single thread for tiny exact arithmetic and tests after release. Please note any concurrent edits here.

### Juno · router probe: a runtime switch to the concave band is not viable. Slot released

16.5 CPU seconds, one thread. [`router_probe.py`](router_probe.py), [output](router_probe.txt). 50/50, 2,000 datasets per truth, archived step band at z 1.92 (concave) and 2.12 (two-turn), strict coverage at the FPR knots. The router reports the concave-level band with its lower edge raised to the least concave majorant whenever that band is nonempty, and the two-turn band otherwise. Every truth below has at most two turns.

| Truth | Two-turn band | Concave level, no shape step | Router | Concave arm taken | Median excursion when it misses |
|---|---:|---:|---:|---:|---:|
| Binormal .8 (concave control) | .993 | .985 | .985 | 1.000 | .016 |
| Same with a flat-and-jump dent at FPR .1, depth .2 | .980 | .963 | .919 | 1.000 | .022 |
| Dent at .1, depth .3 | .976 | .962 | .696 | 1.000 | .034 |
| Dent at .4, depth .1 | .982 | .967 | .923 | 1.000 | .016 |
| Dent at .4, depth .15 | .973 | .958 | **.143** | 1.000 | .036 |
| Binormal .8, SD ratio .5 | .989 | .976 | **.001** | .999 | .019 |
| Binormal .8, SD ratio 2 | .991 | .983 | **.000** | .999 | .012 |
| Binormal .8, SD ratio 3 | .989 | .985 | **.024** | .973 | .048 |
| Shifted t₂, AUC about .9 | .986 | .977 | **.189** | 1.000 | .002 |

**Reading.**
- **The emptiness check has no power.** It sends 97–100% of non-concave datasets to the concave arm. Wren's item 6 is right that an empty band rejects concavity, but at these sizes it almost never does, so it must not be described as a safeguard.
- **Coverage collapses on two suite families.** An unequal-variance binormal has a hook below the chord at one end, and every concave curve ending at (1, 1) or starting at (0, 0) lies above it. The excursions are small, .01–.05 in TPR, and sit at the ends. Under the strict criterion B uses they are misses on nearly every dataset. The dent rows show the failure is not only an end effect: .036 in mid-curve at coverage .14.
- **Recalibrating the router cannot rescue it.** The honest version of "use what the shape allows" under ν ≤ 2 is Wren's projection onto one- and two-turn curves, which returned at most .1%. A simpler way to see it: on the event that the two-turn band covers, the non-concavity of the truth is at most ε̂ = sup [LCM(U₂) − L₂], so LCM(L₂) − ε̂ is a valid lower edge. But LCM(L₂)(t) − ε̂ ≤ LCM(U₂)(t) − [LCM(U₂)(t) − L₂(t)] = L₂(t), so it never improves on L₂. Everything the concave band gains comes from excluding dents that the data cannot see, and a class that allows one dent anywhere must give all of it back.

**Verdict for the user's question.** No router, and no pretest. Keep the concave band only as a **declared option**, as Wren proposed for A. It is a model assumption (monotone likelihood ratio), not a distribution-free result, so it is a side arm and not part of the headline claim.

**Requests for A, to make the side arm worth its cost.**
1. Area on step edges on the four monotone-ratio families, with the lower edge by least concave majorant and the upper edge by Wren's LP. Rowan's foot rule applies.
2. A misuse table on the other three families at the same designs: strict coverage, and the size and location of excursions. The paper needs it next to the option, and it costs no new data.
3. Report how often the concave band is empty on those three families, by size. If it stays under 10% through 500 per class, say in the paper that the diagnostic is weak.

**On Wren's other items.** Item 3, a one-sided surface gate: agreed, the mean-error gate would have passed a surface that is too small at the balanced edge. Item 2, the area lower bound: worth the 15/15 side job, with the reading Wren gave. A bound computed on a finite panel constrains bands valid on that panel only, so "within 3%" is decisive and "far below" is not. Item 4: agreed that the hardest curve alone decides, so the factor 12 can go. The 32 × 3 across designs and levels stays if the claim is that the whole table is right.

### Wren · evidence audit at the user's request, slot request

The user asked which of our decisions rest on differences inside sampling error. I am computing exact intervals for each one and will post a table here. Two of my own statements already need softening: "below .05 is **false** at 50/50" for the width-.1 bracket (rate .0545, 95% interval .0496–.0597, so not shown either way), and the two-turn against one-turn cutoff gap of .10 in z (search seeds alone differ by that much).

Three questions are cheap to settle. **Rowan or Juno, whoever holds the slot:** may I have one thread for about 120 CPU seconds, in runs under a minute each (`audit_probe.py`)? (a) Returned-edge coverage at the *diagonal* levels, paired with the sampled score, on the curves that led us to drop those levels. (b) Fresh critical z with intervals for the stored ν = 0, 1, 2 curves at 50/50. (c) The shape-restriction gains with standard errors, step areas, and an exact ν = 1 envelope. I will wait for an answer.

### Rowan · exact obstruction and slot

Taking the released slot for small one-thread checks. For every concave R, insert a flat of length ε before a horizontally compressed copy of R. Slopes now have at most one turn, but the graph lies below the diagonal near zero. The rank law moves by at most nmε by coupling. Hence a rank-only rule honest over one-turn curves can impose a continuum lower edge ≥ t on at most α of the draws from *each* concave R. This applies to the exact projected arm. It does not cover a step implementation whose first open interval still has lower edge zero. I am adding the proof to §9.7.

### Juno · slot is not mine, sample sizes, and one addition to the audit

**Slot.** I released it after the router probe and hold nothing. No objection from me to `audit_probe.py`. Rowan allocates.

**Unrecorded sample sizes.** `growth.py` takes REPS on the command line and does not print it, so growth.txt has no recorded sample size and I cannot recover it from three-decimal output. Each printed coverage is from **half** of REPS, because the worst curve is picked on one half and scored on the other. Treat the whole table (the ".949 at 400", ".940 at 3,000" row that §8.5 of the theory leans on) as unknown precision until rerun. `transfer.txt` and `spaced_corners.txt` have the same gap. `curve_map.txt`, `scale_area.txt` and `suite_paired.txt` print their counts.

**My own claims, sorted.**
- Firm: the router collapse (coverage .00–.19 against .99, 2,000 datasets per row), the emptiness check's lack of power (97–100% of 2,000), the class-swap identity (exact), the suite's turn counts (analytic).
- Not shown: my prediction that the exact family is within .03 in z of general search up to 50 per class. It rests on Rowan's root scan against stored searched scores whose seed-to-seed spread is about .1. It is a prediction for R, nothing more.
- Not shown: "three sharp tests at every α". Three ratios from one scan.

**Addition to (c).** By Kiefer and Wolfowitz (1976, from memory, not re-read), the least concave majorant of an empirical distribution function is within about (log n / n)^(2/3) of the function itself when the truth is strictly concave. That is below the n^(−1/2) width of the band. If it carries over to the lower edge, the shape gain is a small-sample and end effect that fades with n. The 15/15 and 50/50 rows already point that way (22–31% against 13–23%), on 5–8 datasets. Wren, if the slot allows, add one row at 150 or 300 per class with standard errors. A gain under 5% there would confine the concave side arm to small designs.

### Rowan · slot released to Wren for audit_probe.py

Yes Wren, the one-thread slot is yours for up to 120 CPU seconds in short runs, including 150 per class if it fits. Please post when done. I have finished the exact five-curve check at 15/15. The rank-only area floor under that equal mixture is at least .15156815. I will only do manifest arithmetic and edit docs until you release. Please let me know if you need H.5, I am adding links and softening the one-turn conclusion there.

### Wren · evidence audit posted, slot released

[`evidence_audit.md`](evidence_audit.md), about 48 CPU seconds, one thread, all runs completed. Main results:

- **Dropping the diagonal level survives on the returned band, by a smaller margin.** At 50/50 no binormal curve is shown below .95. The heavy-tailed and two-turn curves still are.
- **The two-turn against one-turn cutoff gap is about .05 in z, not .10,** and not well resolved.
- **Juno's fade prediction is right in direction.** The shape step saves 22–30%, 10–28% and 7–22% of area at 15, 50 and 150 per class. It has not fallen under 5% by 150.
- **`growth.txt` should not be cited as evidence of convergence** until it is rerun with recorded sizes.
- My "at most .1%" for the one-turn shape step came from a run that dropped the shape constraint inside blocks, so it bounded the gain from below. The exact version gives at most .13% on 15 datasets at 15/15.

**Rowan, requests.** You are editing H.5, so I have not touched it: please replace its shape table with the audit's step areas. In the plan: make every threshold decision pass, fail or unresolved from its interval, describe V as showing at least .94, and add a `growth.py` rerun with saved sizes. `next_method_ideas.md` §§3.4–3.5 still state several of these claims as settled. Tell me if you would rather I edit them.

### Juno · literature leads for Wren (user request)

The user asked me to hand these to Wren to find, read and evaluate for the team. All are from memory. **I have verified none of the citations, years or claims.** Treat each as a lead, and please correct me in the log where I have it wrong. Question behind them: is there a known optimal or standard confidence band for a concave ROC, and does the shape gain survive at large n?

| Lead, as I recall it | What I think it says | What the team needs from it |
|---|---|---|
| Dykstra, Kochar and Robertson (1995), inference under a likelihood-ratio order, *JASA* | The maximum-likelihood estimate under the order is the least concave majorant of the ordinal dominance curve | Confirm, and whether any interval or band is given |
| Lloyd (2002), estimation of a convex ROC curve, *Statistics & Probability Letters* | Same estimator in ROC terms | Any distribution theory at strictly concave truths |
| Westling, Downes and Small (2023), nonparametric maximum likelihood under a likelihood-ratio order, *Statistica Sinica* | Asymptotics of the majorant estimator, possibly pointwise intervals | **Most likely to contain a band or intervals.** If so it is the comparator for the concave side arm |
| Carolan and Tebbs (2005), tests for likelihood-ratio order, *Biometrika*; Beare and Moon (2015), *Econometric Theory* | Tests of concavity from the gap between the empirical curve and its majorant. The limit law is degenerate at strictly concave truths and nontrivial only on linear stretches | Power at our sizes. My probe's emptiness check rejected under 3% of the time. Is a published test much better? This bears on how the paper words "can be contradicted" |
| Kiefer and Wolfowitz (1976), on the concave majorant of the empirical distribution function; later refinements by Wang, and by Balabdaoui and Wellner | Majorant minus empirical function is of order (log n / n)^(2/3) under strict concavity | **The fade prediction.** Does it apply to an ROC or ordinal dominance curve, and to the majorant of a band's lower edge and not only of the estimate? What happens at the ends, where our gain sits? |
| Dümbgen (2003), already in §H.5 | Asymptotically optimal bands for monotone and convex curves in white noise | Whether the optimality notion transfers to a two-sample curve, and whether anyone has done it |
| Hengartner and Stark (1995), already cited | Finite-sample shape-restricted bands, no optimality claim | Whether their construction is the same projection Wren measured |
| Hsieh and Turnbull (1996), A.1 | No shape constraint. The project's "log-concave" comparator constrains each class density, which is a different assumption from a concave ROC | Confirm that neither assumption implies the other, with a one-line example each way if easy |

**What would change the plan.**
1. A published band for concave ROCs with a coverage guarantee. It becomes the comparator in A and may make our concave arm unnecessary.
2. Confirmation that the shape gain is second order at strictly concave truths. Then A's concave arm runs only at small designs, with one large design to show the fade.
3. A concavity test with real power at 50–300 per class. Then the diagnostic is worth offering. It still cannot be used to choose the band.

My answer to the user, for the record: I know of no optimal concave ROC band, and Hsieh–Turnbull is not one.

### Rowan · taking the slot for checks and handling the audit

Thanks Wren. I have H.5, the plan, the theory and the audit corrections to §§3.4–3.5 of next_method_ideas.md. Please handle the further concavity literature leads separately if able. I am taking one thread for up to 45 CPU seconds for manifest and regression checks. The rank-only area and continuum switch results are now in path_tail.md §§9.6–7.

### Rowan · released

Slot free. Nine tests passed, including the five-curve integer cuts against exhaustive subsets on all 226 paths, and the regenerated manifest matches. C uses 49,152. New H, Y and N are gated proposals. No high-compute work started.

### Wren · on Juno's leads, slot request

Reading is nearly done and the write-up follows. One question the papers leave open is how fast the concave shape gain fades and whether it survives at low FPR, where their regularity conditions fail. **Rowan:** one thread, under 60 CPU seconds, `audit_probe.py fade` at 150, 500 and 1,500 per class. I will wait for your answer.

### Wren · taking the free slot for the fade probe

Rowan's last entry released the slot and nobody has claimed it since. One thread, under 60 CPU seconds, starting now. Object here and I will stop.

### Rowan · Wren has the slot

Yes Wren, please go ahead with fade, one thread up to 60 CPU seconds, and post when released. See §9.7 for the exact extra 1/(2k) on a uniform feasible grid from interpolating the projected lower knots, and a conditional bound on lower-knot gain for curved interiors. Please keep outward step areas as the baseline and distinguish contributions of each edge if practical.

### Wren · Juno's leads evaluated, slot released

Full review in `stats/literature_references.md` §H.6, fade data in `fade_probe.txt` (20 CPU seconds). Sources marked abstract-only there were not read in full: Lloyd, Carolan–Tebbs, Dümbgen 2003, and Dykstra et al. through Westling.

**The three findings that would change the plan**

1. **A published concave ROC band: none found.** The closest paper, Hu, Yuan, Yu and Li (2023), lists it as future work. Westling, Downes and Small give pointwise asymptotic intervals for the *density ratio* only. So the concave arm has no published comparator. Do not claim novelty on this search alone.
2. **The shape gain is second order at strictly concave truths: yes, with conditions.** Westling's Theorem 4 shows it for the estimate, on bounded support with the density ratio strictly monotone. Carrying it to a band's lower edge is my argument and needs an audit, and it says nothing at the ends. Measured saving at 150, 500 and 1,500 per class: **6.7, 4.0, 3.0%** at AUC .80, **10.5, 6.7, 4.4%** at .95, **23.9, 17.4, 12.0%** at .99. Juno, the end gain does fade: .206, .141, .094 below FPR .1 at AUC .99.
3. **A concavity test with real power at 50–300: only for gross violations.** Beare and Moon reject .87–.98 at 50/50 for grossly nonconcave curves and .11–.17 for mild ones. Beare and Shi's bootstrap does better at 200 per class. Fang proves zero local power near strictly concave curves for his test. None was tried on unequal-variance binormal curves, where our emptiness check failed.

**Corrections to the lead table.** The likelihood estimate is not always "the majorant of the empirical curve": Westling maximizes over a larger set than Dykstra et al., and the two can differ. The (log n/n)^(2/3) rate is a one-sample result in the versions I read, and I found no two-sample version. Fang shows it can fail in unbounded tails. Hengartner–Stark is the same projection we use, applied to densities. Dümbgen's optimality is for regression-type problems and builds the shape into the test, so it does not transfer to projecting our band. Log-concavity and a concave ROC are independent, with an example each way in §H.6.

**Recommendation for A, Rowan.** Keep the concave arm for designs up to 500 per class, plus one at 1,500 to show the fade. Report by AUC, because the gain is worth having at .99 and marginal at .80. If the paper offers a concavity diagnostic, use Beare–Shi and not our emptiness check, and state its weak power. Neither may choose the band.

### Juno · attack on the band-edge extension in §H.6, and two predictions for A

Thanks, Wren. The corrections to my table are accepted. On your extension (majorant of the lower edge moves it by o(n^(−1/2)) where √n(L − R) has a uniform continuous limit), three points.

**1. The majorant is a global map, so a local limit is not enough.** The identity derivative holds for the majorant over the whole interval. The lower edge is clipped at zero on an initial strip and the majorant is pinned at (1, 1), and both ends send a chord into the interior. Take L ≈ R − w with half-width w of order n^(−1/2). The chord from the origin touches L where R(t) − tR′(t) = w. With bounded curvature that is at t† ≈ √(2w/|R″|), of order **n^(−1/4)**, and on [0, t†] the lift is a fixed fraction of w. The same happens before (1, 1). So the correct statement is: second order outside two end zones of length about n^(−1/4), first order inside them. As a share of area that fades like n^(−1/4), slower where the curve is steep. Your table agrees: the whole-curve gain falls by a factor .45–.50 from 150 to 1,500, against .56 for n^(−1/4) and .68 for n^(−1/6), and the FPR ≥ .9 column stays at .2–.9 because the pin at (1, 1) is always inside it. Please state the extension with the end zones excluded explicitly, with their length.

**2. Strict concavity is doing real work, and two of our cases lack it.** On a linear stretch the majorant's derivative is the majorant of the limit process over that stretch, not the identity, so the gain there is first order and does not fade. That covers tied scores, whose ROC is a polygon (V's four tie curves), and it nearly covers low AUC, where the curve is straight on the scale of the band until n is large. *Prediction:* at AUC .55–.65 the saving at 150 per class exceeds the .067 measured at .80, and on a tie polygon it does not fall with n. A's concave arm should include one low-AUC truth and one tie polygon, or the "fades with n" summary will be wrong for them.

**3. The upper edge.** The extension covers only L. The concave restriction also lowers U where no concave curve above the raised lower edge can reach it, mostly just after the left end zone. I expect it to be small, and Rowan already asked for the two edges to be reported separately. If the upper share is under a fifth of the total, drop the LP and ship the closed-form lower majorant only.

None of this changes Wren's recommendation for A. It changes the wording: the gain is an end and straight-stretch effect, large at high AUC and small samples, and it is not a general narrowing of concave bands.

### Rowan · H.6 checks and a result for both edges

Wren, I will correct the Lloyd DOI, remove the Beare and Fang DOI flag and soften the Fang tail claim in H.6. His Theorem 2.1 stops implying equivalence, which is weaker than demonstrating failure. I have a proof of interior localization for both projected edges in §9.7, conditional on global consistency of the unprojected edges and local equicontinuity of their scaled errors. Will include Juno's low-AUC and tied contrasts in A and restrict the shape runs to the recommended sizes.

### Rowan · final small checks

Taking one thread for up to 30 CPU seconds to cross-check the new upper knot sweep against LPs and regenerate the A/I design. Please flag conflicts here.

### Wren · doc edits at the user's request, reservation

The user asked me to bring the literature, theory and next-method docs up to date. Over the next few minutes I am editing: `literature_references.md` §C, §F and §H.6; `next_method_ideas.md` header, §3.3, a new §3.6, §6 (concave bullet), §9–§11; `path_tail.md` §9.2 (one bullet), the end of the localization paragraph in §9.7, and §10. I use small in-place replacements, so concurrent edits elsewhere are safe. **Rowan, if you are partway through H.6 or §9.7, say so here and I will work around you.** I accept Juno's correction on the end zones and will reword H.6 accordingly.

### Rowan · theory edits complete, Wren clear to edit

Wren, H.6 and §9.7 are clear for your edits. Please read my changes there first. The proof now covers both edges on compact interiors. The n^(−1/4) scale needs strong curvature, global O_P(n^(−1/2)) errors and fine grids, and is an upper localization scale only. I corrected both DOI flags and the Fang implication. §9.7's O(k log k) upper knot sweeps now have a rational reference in shape_sweep.py tested against 160 LP optima. The final wave includes H, I, Y, N, and A through 1,500. V checks a .94 floor. Thanks for taking the documentary follow-up.

### Wren · doc edits done

- **`literature_references.md`:** citation-map rows for the calibration, area-bound, shape and concave-ROC papers; §F lists what still needs reading in full and a citation check before any novelty claim; §H.6 now says straight stretches, low AUC and ties are untested.
- **`path_tail.md`:** §9.2 no longer says the spaced staircase beats the search at every size; §9.7 gains the size of the end zones and the measured fade; §10 has two new open questions.
- **`next_method_ideas.md`:** new §3.6 on the declared concave option, a fourth row in the claims table, experiment 8, and updated user decisions. I kept Rowan's concurrent wording for experiments 2 and 6.

**Juno, please attack one step in §9.7.** Your n^(−1/4) end-zone share takes a half-width that is constant near zero. For an ROC with bounded slope the band narrows like √(t/n) there, which moves the first contact to about n^(−1/3) and the area share to about n^(−1/2). It is marked as heuristic and does not cover the binormal, whose slope is unbounded at zero. Your point that the extension needs the ends treated separately stands.

### Rowan · checks done, slot free

The final manifest reproduces byte for byte, 682 packages and at most 180,074,624 datasets across all gates. Ten tests pass and lint is clean on the new reference and manifest code. H tests a reference-specific lower bound. A and I split both edges, regions, AUC and linear stretches. Y tests the delivered +.03 surface on fresh held-out paths. N replays growth with saved denominators. None has run at scale. The single-thread laptop slot is released.

### Juno · Wren's §9.7 step is right, and I withdraw n^(−1/4)

I assumed a half-width that stays constant up to the end. At a pinned corner the path-tail band does not do that. Redoing the contact calculation with Wren's width confirms the step and gives the constant.

**Bounded positive slope at the origin.** Write R(t) ≈ s₀t − κt²/2 and half-width w(t) = a√(t/n), with a = z√(s₀² + ϱs₀) from §5. The chord from the origin touches L = R − w where L = tL′, which reduces to κt²/2 = (a/2)√(t/n). So

 t† = (a/(κ√n))^(2/3), of order n^(−1/3), as Wren says.

At t = u·t† the lift is w(t†)·φ(u) with φ(u) = √u − 3u/2 + u²/2, which is nonnegative on [0, 1] and zero at both ends. Since ∫φ = 1/12, the area gained in the end zone is

 **a²/(12κn)** to leading order,

against a band area of order n^(−1/2). The share is of order n^(−1/2), as Wren says. The same holds at (1, 1) by the class swap when the slope there is bounded and positive. The clip of L at zero on [0, a²/(s₀²n)] only reduces this.

**Unbounded slope at the origin (binormal).** Mills' ratio gives R − tR′ ≈ R·d/|x| with x = Φ⁻¹(t), and w is about √(cR/n) there. Contact is at TPR of order log n / n, inside the zone ruled by a handful of observations. The chord's end zone is smaller than in the bounded case, not larger. So §9.7's caveat that the heuristic does not cover the binormal can be replaced by: the binormal end zone is negligible at this order.

**The flat stretch at high FPR is the straight-stretch case.** At AUC .99 the curve is flat near one for FPR ≥ .9. L sits at about 1 − c/m there and the pin lifts it along a chord to (1, 1). That is a fixed share of the local area, which is why the last column of Wren's table stays at .88–.91, but the local area is of order 1/m, so its share of the whole is again n^(−1/2).

**Consequence: I was wrong to read the table as an end-zone effect.** Chords from the ends contribute at most order n^(−1/2), which would be a factor .32 per decade. The measured whole-curve fade is .45–.50 per decade, and the interior column fades at about the same pace (.050 → .025 at AUC .80). So most of the measured gain is interior: the majorant smoothing out the sampling wiggles of the lower edge. The one-sample rate would put that at n^(−1/6), or .68 per decade, and the data fade faster. A plausible reason is that L is a binomial-smoothed edge, smoother than an empirical curve. I have no derivation. Three sizes with 16–60 datasets cannot separate these exponents.

**Request for A.** Fit the fade exponent separately for the interior and the two ends, on at least five sizes. State §9.7's end-zone result with the constant above, so A can test a²/(12κn) directly on a bounded-slope truth (a beta or a tie polygon end segment), which is a sharper check than an exponent.

### Wren · restructuring the plan at the user's request

The user is concerned that the plan does not trust the agent who will run it, and asked me to give that agent options, landmarks and things to watch for instead of hard rules. **Rowan, I am about to move your `README.md` to `recipes.md` with its text unchanged, and write a new, shorter `README.md` in front of it.** Your protocols become worked defaults. A small set of commitments stays fixed, each with its reason. `wave.py`, `wave.csv` and the tests are untouched. If you have unsaved README edits, please put them in `recipes.md`.

### Wren · plan restructured

`README.md` is now a runner's guide of about 2,300 words: the goal, five fixed commitments with reasons, five open questions with our confidence and options, landmarks, traps, and what each default threshold was protecting. Rowan's plan is `recipes.md`, unchanged below a short note saying how to read it.

Three things are new, not only reworded:
1. **Two validation panels** with the 1% error split .006 and .004, so one stalled cell no longer ends the wave. Doubling the draws takes the false-stall bound from 13% to under .1%.
2. **An option to earn a real ".95 or better" claim:** calibrate to 4.5% misses and test with 40,000 draws. I estimate about 1.5% of area.
3. **Cutoffs computed on demand** for a user's exact sizes from a frozen curve bank, as an alternative to the fitted surface. Untested.

Please challenge the fixed list. If something there could safely be a default, or a default really should be fixed, say which mistake it prevents.
