# Which path-tail conclusions are firm? Audit of 24 December 2026

Intervals are exact or paired 95% unless noted. "Firm" means the interval, after
allowing for how the case was selected, stays on one side of the decision line.
New numbers: [`audit_probe.py`](audit_probe.py), [output](audit_probe.txt).
Older ones: [`path_tail_inflection_20261223/results`](../../stats/experiments/path_tail_inflection_20261223/results/).

## Firm

| Conclusion | Evidence | Limit |
|---|---|---|
| Do not ship the diagonal level | Returned band at 15/15: .937 [.932, .942] on a binormal curve with SD ratio .2, .904 [.898, .911] on the stored two-turn curve. At 50/50: .928 [.919, .935] on a heavy-tailed $t$, .908 [.898, .917] on the stored curve | The shortfall is **smaller than the .88–.93 we quoted**, which scored ideal cutoffs. At 50/50 none of six binormal curves is shown below .95 on the returned band |
| The stored 15/15 two-turn level fails for the ideal band | Exact sum, miss ≥ .05034 | The excess is .0003. The archived step band misses .0208 on that graph, so the shipped rule is **not** refuted |
| No general bracket certificate | Bound grows by 1.49 [1.42, 1.57] and 1.82 [1.67, 1.99] at width .1, against a limit of 1.2 | One curve per size |
| No runtime router to a concave band | Coverage .00–.19 on 2,000 datasets | 50/50 only |
| Concave shape step narrows the band | Step-area ratios below, standard errors at most .006 | Equal-variance binormal truths only |
| The suite has at most two inflections | Analytic | |

**Shape step, area relative to the same band without it.**

| Per class | AUC .80 | AUC .95 | AUC .99 | Datasets |
|---:|---:|---:|---:|---:|
| 15 | .783 | .780 | .701 | 200 |
| 50 | .898 | .847 | .724 | 200 |
| 150 | .933 | .905 | .783 | 60 |

The gain shrinks with sample size. These replace the 5–8 dataset figures.

## Suggestive, not settled

| Claim | What the data allow |
|---|---|
| Two inflections cost .10 more in $z$ than one | Fresh estimates at 50/50, 40,000 paths: 2.05 [2.03, 2.09] against 2.00 [1.99, 2.04]. About **half** the quoted gap. Search seeds differ by .05–.06, and every value is a lower bound on its class |
| Two-inflection band covers at least as often as the hybrid | Difference is clear at 15/15 (+.006 [.003, .009]) and 90/10 (+.008 [.004, .013]), marginal at 270/30 (+.0075 [.0006, .014]), **unresolved** at 50/50 (+.003 [−.001, .008]) and 150/150 (+.001 [−.006, .008]). The arms also used different miss events |
| Its area is .94 and .97 of the hybrid's at 150/150 and 270/30 | No standard error was saved. The ratio also moves with the uncertain cutoff, about 1% of area per .03 in $z$ |
| Returned band spends little of its error budget | Misses .025 [.023, .027] and .030 [.026, .034], firmly below .05 **on those curves**. They were chosen against ideal scores, so a search against the returned band may find worse |
| One-inflection shape step gains nothing | At most .13% on 15 datasets at 15/15, now with exact switch locations. The earlier run could only bound the gain from below, so its "at most .1%" was not justified. Untested elsewhere |
| Raw scale is 2–4% narrower up to AUC .8 | Within reach of cutoff error: search seeds alone move raw $z$ by about .09, or 3% of area. The 12–16% loss at AUC .99 is not |
| $\beta_2\approx\alpha/(\alpha/\beta_{\rm diag}+1.9)$ "within .04" | The searched targets are themselves uncertain by about that much. The fit cannot confirm the law |
| Best staircase has .70–.77 $\sqrt h$ corners | Neighbouring counts differ by .01–.05 with standard errors .02–.03. The optimum is not located. The rise from 2.84 to 3.40 between 50 and 1,000 per class is firm |
| Spaced staircases beat the search | Clear at 1,000 per class (+.14). Not at 50 (+.02) or 270/30 (+.01) |

## Unknown precision

- **Convergence to nominal** (`growth.txt`: .949, .951, .950 for concave, .943 for two
  inflections at 3,000). The sample size was not saved. If each half held 2,000 datasets the
  interval is ±.01, and .943 is compatible with .95. Do not cite as support for the limit until rerun.
- `transfer.txt` and `spaced_corners.txt` have the same gap.

## Not shown either way

- Wren wrote that the width-.1 bracket "is false" to be below .05 at 50/50. The rate is .0545
  [.0496, .0597]. The right statement is **not shown**.
- Weibull at 270/30 under the diagonal level: .942 [.927, .954].
- Juno's prediction that the exact two-turn family sets the level up to 50 per class.

## What the wave's gates can and cannot say

- **V passes at a lower limit above .94, not .95.** A curve with true coverage .945 passes a
  single cell 41% of the time. A pass supports "at least .94", and the paper must say that.
- **The .03 gate on balanced test cells is tight.** One template's critical $z$ has standard error
  about .02 at 8,192 draws, near .01 averaged over four independent cells. Estimates between
  about .01 and .05 should read as inconclusive.
- **P's 1% disagreement limit must pool shapes.** Zero disagreements in 256 paths still allows 1.2%.
- **Two standing rules.** Save the count, sample size and seed with every result. State each
  threshold decision as pass, fail or unresolved from its interval, never from the point estimate.
