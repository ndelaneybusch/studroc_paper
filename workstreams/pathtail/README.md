# Path-tail wave 1: a guide for whoever runs it

You are being handed a promising method, a lot of prior thinking, and a budget. Your job is to find the best version of this band that we can honestly stand behind, or to find out why there isn't one. You will know things we don't, because you will have seen the results. **Use your judgment. When this guide and the evidence in front of you disagree, follow the evidence and write down why.**

| File | Use it for |
|---|---|
| [recipes.md](recipes.md) | Detailed protocols for every stage named by a letter below. Good defaults, not orders |
| [wave.csv](wave.csv), [wave.py](wave.py) | A costed starting inventory. Resize, drop, merge and add freely |
| [evidence_audit.md](evidence_audit.md) | Which earlier findings are firm and which only looked firm |
| [Theory](../../stats/path_tail.md), [ideas](../../stats/next_method_ideas.md), [literature §H](../../stats/literature_references.md) | Why things work, and what has been tried |
| [collab.md](collab.md) | The full argument, including ideas we dropped |

## What a great outcome looks like

Keep two reference methods in view. [Pure ELL](../../stats/ell_band.md)
provides the distribution-free finite-sample guarantee. The
[hybrid](../../stats/hybrid_band.md#37-simulation-evidence) is a strong
practical option across the paper's families. Its local floor leaves
known [adversarial cases](../../stats/hybrid_band.md#a-continuous-ramp-at-auc-90) exposed.
Report these separately from representative performance. Keep strict
coverage as the primary check and report the size and location of misses
alongside area. Prefer a challenger on the strength of paired results
for the intended use cases. Retaining the hybrid is a valid outcome.

1. A band whose coverage holds **curve by curve**, not only on average. The user cares most about a low risk of falling below nominal on any reasonable ROC.
2. As narrow as that allows, and clearly narrower than the hybrid where it matters, especially at high AUC.
3. A claim we can state in one sentence and defend, with its assumption in plain sight.
4. Cutoffs a user can get for their own sample sizes.

A clear negative is also a good outcome. So is a different band from the one we describe, if you find a better one.

For paired comparisons, use the same datasets and score the actual
returned edges. Include the ramp and its reflection with class sizes
swapped. Label continuum ELL and [grid-calibrated ELL](../../stats/ell_band.md#45-calibration-for-a-fixed-reporting-grid-proposed)
separately. For a declared concave population, apply the same
[shape projection](../../stats/path_tail.md#97-what-a-concave-declaration-buys)
to all methods and report empty feasible sets. Each method retains
its own in-class coverage guarantee, if any.

For randomized bands, fresh validation draws include all algorithm
randomness. The [single all-pass test](../../stats/path_tail.md#95-calibrating-on-a-finite-panel)
works for a frozen rule. Calibrating a cutoff by order statistics
also requires nesting across levels, which remains open for the
adaptive hybrid.

## What makes the evidence persuasive

The design can change as you learn. These are the questions a reader will need answered, whatever route you take.

| Question | What helps |
|---|---|
| Which band did we evaluate? | Score the returned edges on the completed graph, including both sides of jumps. Twice we got misleading answers from a slightly different band. |
| How independent is the check? | Fresh draws after selection give a clean answer. If you use an adaptive design, explain how the uncertainty accounts for selection. |
| How was the class chosen? | Our theory assumes the class and cutoff are chosen independently of the observed ROC. Choosing concavity from the data drove coverage down to .00–.19 on ordinary non-concave curves. [Theory §9.7](../../stats/path_tail.md#97-what-a-concave-declaration-buys) explains part of why. |
| Could someone check the result? | Counts, seeds, intervals and failed cases are particularly useful. One key table is unusable today because nobody saved its sample size. |
| How far does the result reach? | A panel check speaks to those curves. A guarantee for the whole class takes a separate argument. |

No cluster allocation exists yet. Within the compute available, use your judgment about where to go next. A change in the paper’s central claim or a need for additional resources is worth discussing with the user.

## Where the value is

Five questions decide the outcome, roughly in order of how much they matter. The order is our guess. Our confidence is stated so you can weigh it.

### 1. How much width is the step output wasting?

- **What we think:** probably a lot at small samples. The returned band misses only 2.5–3.0% on its stored hard curves where 5% is allowed. Those curves were not searched against the returned band, so the true slack may be smaller.
- K is a cheap early check if grid choice could change the search. Exact calculations on a few small designs may settle the question just as well.
- **Your options:** denser FPR knots. FPR and TPR knots together, which restores symmetry between the classes. Evaluating wherever the band bends. The cheap monotone envelope in recipe P4, if the reference majorant is too slow. Something we did not think of.
- Holding the cutoff fixed helps isolate the effect of the grid. Matching miss rates answers the practical width question. A change to the returned band can change its calibration.

### 2. Have we found the hardest curves?

- **What we think:** the shapes are about right (jumps at the ends, one interior corner), and the numbers are not. Two search seeds on the same problem differed by .05 to .1 in $z$, or roughly 2–3% of area.
- **First look:** R at 15 and 50 per class, which needs no simulation, then S and F on the six pilot sizes.
- **Signs it has converged:** different optimizers and starts agree. Finer curves stop helping. Randomly kept rejects never beat the winners. The exact family from R is matched or beaten.
- **If it keeps climbing,** ask why before adding compute. A real climb with finer curves would mean two inflections is not a tame class, which is a finding. Options then: declare one inflection, bound the bend in some natural unit, or fall back on the staircase level.
- **Your options:** search is pure exploration, so change the optimizer whenever you like. CMA-ES, gradients through the segment likelihood, reweighting one bank of bands for nearby curves, or shapes built by hand from what the winners have in common.

### 3. How should users get a cutoff for their sample sizes?

- **What we think:** a smooth surface over $(n_0,n_1)$ is plausible above about 30 per class. Below that, discreteness makes it bumpy. We are unsure the hardest shapes transfer between sizes.
- **An alternative we like and have not tested:** skip the surface. Freeze a bank of hard curves and **compute the cutoff on demand** for the user's exact sizes, then cache it. No interpolation error, and it still depends only on sample sizes. The cost is runtime and the same question of whether shapes transfer.
- **Also reasonable:** a table at common sizes, or a deliberately conservative formula. Pick by width lost per unit of trouble.
- **Watch the balanced edge.** Seven of the eight suite designs have equal classes.

### 4. How much better could any band be?

- H is especially useful when an expensive search hinges on a small gain. On the five-staircase check at 15/15 the [area lower bound](../../stats/path_tail.md#96-a-lower-bound-on-expected-band-area) rises from .15156815 to .20816475 for native outward steps. Consider repeating H on C’s finalists with K’s representation. Ruling out 3% on that mixture might redirect effort toward another grid or a population where smaller gains matter. A cheap O pilot may answer the practical question faster. Neither calculation validates coverage.
- **Where extra width might be:** combining the raw and local scores (O), a cutoff that varies along the curve, or spending the error differently between the two edges. We expect a few percent at most. We could be wrong, since nobody has measured the headroom.

### 5. Which assumption should the user declare?

- **What we think:** at most two inflections. It covers every family in the suite. One inflection would exclude the Student-$t$ and saves little, about .05 in $z$ and poorly resolved.
- **Concave ROCs** allow a much narrower band at high AUC and small samples (30% less area at AUC .99 and 15 per class, 12% at 1,500). Offer it as a declared option, not a default. Recipes A and I.
- This is the user's call. Bring them the price of each choice, not only a recommendation.

## One possible route

**Get oriented** (P, K, and R at 15 and 50) → **pilot search** on six sizes (S, F, C) → **pause and rethink** → widen, change course or stop → **confirm** (G, D/J, V) → **paper comparison** (B).

The pilots should tell you which question now deserves attention. A short note on what surprised you and how it changes the next experiment will help others follow the reasoning.

**Budget.** The recipes add up to about 4,800 CPU-hours at their caps, none of it allocated and all of it guessed before timing anything. Once a total is agreed, treat the split as a portfolio:

- Hold back **about 15% from the start** for ideas you have along the way. Late S designs, D and X are the easiest places to find it.
- Buy the information that could change your mind. If two outcomes of a run lead to the same next step, skip it or shrink it.
- For surfaces over sample sizes, the user prefers many designs with few draws each, plus a few heavily sampled anchors.
- If the budget is small: six pilot sizes done properly beat 32 done thinly.

## Landmarks

Numbers to compare against as you go. A mismatch is not a failure. It is the most useful thing that can happen early, so chase it before building on top.

| If you compute | Expect about | If not |
|---|---|---|
| Critical raw $z$ on the diagonal at 50, 300 and 1,000 per class, α = .05 | 2.09, 2.58, 2.71 | Mesh or endpoint handling differs |
| Local critical $z$ for the stored two-inflection curves at 50/50 | 2.00–2.09 | Check vertices, which were rounded to five decimals |
| Miss rate of the ideal band on the [G.3 curve](../../stats/path_tail.md#g3-a-two-turn-counterexample-at-15-per-class), 15/15, $z$ = 2.05 | at least .0503, exact | A bug. This one has no sampling error |
| Same curve, archived step band | .0208 | Fine if your output rule changed, otherwise check |
| Swapping the two classes | Scores identical. Step output need not be | A score mismatch is a bug |
| Concave shape saving at 150 per class, AUC .80 / .95 / .99 | 7%, 10%, 22–24% | Check that both edges and both sides of jumps are used |
| Archived dense scorer at 3,000 per class | 2.5 ms per path, one thread | Re-price everything from your own timings |

## Traps we fell into

- **A coarse mesh looks like good news.** At 3,000 per class it hid .34 of critical $z$. Meshes need to scale like $\sqrt n$. A coarse height grid can also fake a gain from shape restriction.
- **Family averages hide bad curves.** Averages near .95 contained curves at .92.
- **The winner of a noisy search looks harder than it is.** Re-score winners on fresh paths before believing them.
- **The left side of a jump matters.** Leaving it out took one of our estimates from .054 to .040.
- **An average error near zero can still leave the cutoff too low half the time.** Look at the bad side separately.
- **Agreement within noise is not confirmation.** Our formula for transferring cutoffs fits within .04, and its targets are uncertain by about that much.
- **Tidy theory can mislead at real sample sizes.** Below roughly a million per class, the worst case is set by how many corners the sample can resolve, not by the asymptotic constants.

## When a threshold trips

The recipes contain many cutoffs: 3% of area, .03 in $z$, 1% disagreement, a 20% stopping rule. Each is a rough answer to "is this big enough to care about?". Treat a trip as a prompt to look.

| Default | What it protects | Reasonable alternatives |
|---|---|---|
| Look closely at savings under 3% of area | Complexity nobody will thank us for | Keep it if it is free to implement, or concentrated where users need it |
| Search gains around .03 in $z$ | A cutoff that keeps moving | Accept a larger gap and widen by it, if the area cost is small |
| Fast and reference code agree within 1% | Silent bugs | Zero disagreement on tiny exact cases matters more than the 1% |
| Check transfer at each held-out size | Overpromising | Use direct or on-demand cutoffs, or restrict the sizes offered |
| Reassess spending at each stage | Someone else's compute | Move money between stages. Ask if the total must grow |

**If a second attempt seems likely,** consider reserving two independent validation panels before examining either. One way to share the 1% error between attempts is .006 and .004. If the first stalls, you can diagnose, fix, and try once more without cheating. At 20,000, 32,000 and 20,000 draws per cell (α = .05, .20, .50) the chance of a false stall is under .1%, against about 13% at the original draws, if true misses are at 95% of their allowance. The first panel then needs 18,885, 25,464 and 9,979 covered draws per cell, and the second 18,889, 25,474 and 9,989.

**Consider buying a stronger claim.** That gate shows coverage above .94, not .95. If the cutoff is set for 4.5% misses instead of 5%, a curve sitting exactly there passes a direct test of ".95 or better" 99% of the time with 40,000 draws (38,102 needed). We estimate the price at about 1.5% of area. That may be the best trade in the plan.

## If things go differently

- **The reference band is too slow.** Take the cheap envelope through its own calibration, or restrict the sizes. Never carry a cutoff from one band to another.
- **The area advantage disappears** after honest calibration. Find out where it went: worst-case curve, step output, or safety margins. B's ledger is built for this. A band that wins only above AUC .9 may still be worth publishing.
- **A hard curve turns up late.** That may be the most informative result. If you revise the band in response, a fresh panel with error allowance for the retry can assess the revision.
- **Your own idea looks better than ours.** Give it a small, fair test on the same paths, then back it from the reserve.
- **Nothing beats the hybrid.** Say so plainly, with the evidence, and tell the user what you would try next.

## Leaving a trail

Keep a short running log here: what you expected, what you saw, what you chose, and what you decided against. A few lines per decision is plenty. The next person should be able to disagree with you intelligently.
