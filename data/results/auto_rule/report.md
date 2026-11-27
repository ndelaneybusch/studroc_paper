# Routing rule for `auto`: when the unfloored fiducial band is safe

## Summary

**The decision.** The `auto` mode chooses between two ROC confidence bands using only what it can see: the two class counts and the AUC. The *unfloored fiducial band* is narrow and fast. The *hybrid* adds an exact ELL floor at the two ends of the curve, which protects against the unfloored band's known failure: when the ROC has a convex hook in a corner that few observations reach, the unfloored band misses the true curve more often than its nominal 5%. Where the unfloored band is safe it is preferred, because it is narrower at small samples, much faster at large ones, and closer to nominal (Section 1). This report finds where it is safe.

**Recommended rule.** Use the unfloored band when all of the following hold, and the hybrid otherwise (`n_min` and `n_max` are the smaller and larger class counts):

- the smaller class has at least 150 cases.
- the AUC is low enough for the sample size: `n_min * (1 - AUC)^1 / ratio^0.167 >= 50`. The left side grows with the expected number of minority cases beyond the ROC's corner, so the largest AUC allowed rises with the smaller class.
- the AUC is below a ceiling that falls with imbalance: `1 - AUC >= 0.05 * ratio^0.5`, so the AUC is at most 0.95 for balanced classes.

In one line: `n_min >= 150 and n_min * (1 - AUC)^1 / ratio^0.167 >= 50 and 1 - AUC >= 0.05 * ratio^0.5`.

**What safe means.** A *miss* is a dataset whose band fails to contain the true ROC somewhere; at 95% confidence the target miss rate is 5%. At every setting the rule admits with a larger class of at most 10,000, the fitted model gives at least 90% probability that the miss rate is at most 5%. This holds for the worst score distribution in the two families known to break the unfloored band, Student-t location shift (degrees of freedom from 1.1 to 30) and heteroscedastic Gaussian (sigma ratio (positive / negative) from 0.2 to 5), with either class as the minority. The largest best-estimate miss rate the rule admits there is 4.74%.

**Where it routes.** The largest AUC sent to the unfloored band, by the size of the smaller class and the class ratio. Above it, and wherever the table says hybrid, the hybrid is used:

| smaller class | 1 : 1 | 2 : 1 | 4 : 1 | 6 : 1 | 9 : 1 | 19 : 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | hybrid | hybrid | hybrid | hybrid | hybrid | hybrid |
| 250 | 0.800 | 0.776 | 0.748 | 0.730 | 0.712 | 0.673 |
| 500 | 0.900 | 0.888 | 0.874 | 0.865 | 0.850 | 0.782 |
| 1,000 | 0.950 | 0.929 | 0.900 | 0.877 | 0.850 | 0.782 |
| 3,000 | 0.950 | 0.929 | 0.900 | 0.877 | 0.850 | 0.782 |
| 10,000 | 0.950 | 0.929 | 0.900 | 0.877 | 0.850 | 0.782 |

**Evidence.**

- The model of the miss rate predicts held-out data well: between predicted rates of 2% and 12%, predictions are within 0.9 percentage points of observed rates (Section 3).
- At 42 fixed settings, each simulated up to 1,000 times, 38 observed miss rates have 95% intervals that contain the model's prediction (Section 4).
- Without any model: of the 674,978 simulated datasets the rule admits, 2.35% missed, and no group by family, class ratio and shape is significantly above 5% (Section 6).
- The previous rule, fitted before the rounds placed around the settings that bound it (`n_min >= 250 and n_max / n_min <= 6 and n_min * (1 - AUC)^2.5 >= 3.7`), admits 0 settings that fail the same test; the recommended rule admits none (Section 5.4).

**Limits.**

- Only the two families above are modelled. They are the known failure modes, but other score distributions are not covered.
- Above a larger class of 10,000 the simulated data are sparse and the rule is not held to the 90% test; there the floor costs far more compute and buys no width (Section 1). The 9 replicated settings measured there that the rule admits missed at 2.5%-5.1%, none significantly above 5%; the model's best estimate, extended past its data, reaches 5.61% at the edge of the design (Section 5.5).
- The study evaluates the rule at the true AUC; at runtime the empirical AUC stands in for it.
- The rule sends 71.2% of the grid to the hybrid; 8.1% of that is safe with 80% confidence, mostly in slivers along the rule's boundary. The largest such region has a smaller class of 79-276, AUC 0.550-0.811 and class ratio 9-19. A second clause beside the rule would route a further 1.6% of the grid without new draws (Section 5.6).
- Shares quoted below count points of an evaluation grid (log class size, probit AUC, ten class ratios) without weights. They compare candidate rules and do not estimate how often users are routed. The recommended rule admits 28.8% of the grid and 81.3% of the safe settings with a larger class of at most 10,000.

## 1. What routing buys

The earlier studies computed both bands on the same datasets, so they can be compared directly. The table pairs them for the two families of this study at the study's alpha; each miss rate is from the family in which it is higher.

| n_min | n_max | class ratio | datasets | hybrid area / unfloored area | unfloored miss rate | hybrid miss rate |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 5 | 1 | 11,995 | 1.43 | 1.3% | 0.0% |
| 15 | 15 | 1 | 203,995 | 1.57 | 2.5% | 0.9% |
| 9 | 21 | 2.33 | 11,995 | 1.51 | 2.6% | 0.9% |
| 3 | 27 | 9 | 203,995 | 1.45 | 2.9% | 0.8% |
| 50 | 50 | 1 | 203,995 | 1.32 | 2.8% | 1.8% |
| 30 | 70 | 2.33 | 11,995 | 1.32 | 4.1% | 1.9% |
| 10 | 90 | 9 | 203,995 | 1.41 | 4.7% | 1.7% |
| 150 | 150 | 1 | 203,995 | 1.13 | 4.6% | 2.0% |
| 90 | 210 | 2.33 | 11,995 | 1.13 | 6.1% | 1.9% |
| 30 | 270 | 9 | 203,995 | 1.23 | 5.7% | 2.0% |
| 500 | 500 | 1 | 203,995 | 1.04 | 3.4% | 2.2% |
| 300 | 700 | 2.33 | 11,995 | 1.04 | 5.0% | 2.5% |
| 100 | 900 | 9 | 215,990 | 1.09 | 6.6% | 2.3% |
| 1500 | 1500 | 1 | 203,995 | 1.01 | 2.8% | 2.4% |
| 900 | 2100 | 2.33 | 11,995 | 1.01 | 3.9% | 2.8% |
| 300 | 2700 | 9 | 203,995 | 1.03 | 5.1% | 2.5% |
| 5000 | 5000 | 1 | 203,995 | 1.00 | 3.1% | 3.0% |
| 3000 | 7000 | 2.33 | 11,995 | 1.00 | 3.3% | 2.9% |
| 1000 | 9000 | 9 | 203,995 | 1.01 | 4.2% | 3.1% |

- **The unfloored band can exceed the target.** Its miss rate is above 5% at 4 of these sizes, up to 6.6%, all with a smaller class of 300 or less; 4 of them have unequal classes. The hybrid's miss rate there is at most 2.5%. These are averages over shapes, so the worst shapes fail by more. This is what the rule must screen out.
- **At small samples the floor is costly.** With at most 50 cases in the larger class the hybrid is up to 1.6 times as wide as the unfloored band.
- **At large samples it buys nothing a user needs.** With 5,000 or more in the larger class the two areas agree within 0.9%. The floor still lowers the miss rate under imbalance, but further below the target, which is no gain when closer to nominal is better.
- **And it is slow there.** The hybrid's ELL floor needs a calibration for every new pair of class sizes. Timed once per size on this machine:

| positives / negatives | unfloored (s) | hybrid (s) |
| --- | --- | --- |
| 1,000 / 1,000 | 0.3 | 0.7 |
| 1,000 / 9,000 | 0.7 | 34.0 |
| 10,000 / 10,000 | 1.2 | 37.9 |

So the rule's job is to find where the unfloored band is safe and to send everything else to the hybrid.

## 2. Data

Each draw is one simulated dataset: scores from one of the two families at a chosen shape and AUC, at chosen class counts, with a record of whether the unfloored band missed the true ROC. The earlier studies sit on a few fixed sample sizes; this study's rounds placed draws between them and where the answer was least certain.

| source | description | draws | larger class | miss rate |
| --- | --- | --- | --- | --- |
| shape_auc_study | Shape x AUC study, 50% prevalence, fixed sample sizes | 1,151,814 | 15-5,000 | 2.8% |
| shape_auc_study_p10 | Shape x AUC study, 10% prevalence, fixed sample sizes | 959,828 | 90-9,000 | 4.6% |
| nov11 | Main simulation suite, 50% prevalence, fixed sample sizes | 83,923 | 15-5,000 | 3.0% |
| nov11_p10 | Main simulation suite, 10% prevalence, fixed sample sizes | 59,945 | 90-9,000 | 5.3% |
| nov11_p30 | Main simulation suite, 30% prevalence, fixed sample sizes | 71,934 | 21-7,000 | 3.1% |
| round0 | This study, 69% near the 5% contour, 31% spread over the design space | 67,842 | 10-99,997 | 4.2% |
| round1 | This study, 75% where the surface was least certain near 5%, 25% spread over the design space | 14,914 | 10-99,993 | 3.0% |
| round2 | This study, 75% where the surface was least certain near 5%, 25% spread over the design space | 14,886 | 10-99,925 | 3.6% |
| round3 | This study, 75% where the surface was least certain near 5%, 25% spread over the design space | 19,892 | 10-99,875 | 3.4% |
| round4 | This study, 100% replicated fixed cells | 21,000 | 120-80,000 | 4.5% |
| round5 | This study, 100% around grid points that fail the assurance test only through uncertainty and bound the rule | 48,620 | 224-12,189 | 2.8% |
| round6 | This study, 100% around grid points that fail the assurance test only through uncertainty and bound the rule | 47,555 | 2,132-11,699 | 2.9% |
| round8 | This study, 100% replicated fixed cells | 16,000 | 120-3,000 | 3.0% |
| round7 | This study, 100% replicated fixed cells | 8,000 | 210-1,000 | 4.5% |

## 3. The model of the miss rate, and how well it predicts

For each family the probability that the band misses is modelled as a smooth function of four quantities: the expected number of each class beyond the ROC's corners, `n_pos (1 - AUC)` and `n_neg (1 - AUC)`; the AUC; and the family's shape parameter. The model (a Gaussian process classifier) gives, at any setting, a best estimate of the miss rate and how uncertain that estimate is. The rule uses both.

Held-out check: the data were split into 5 parts, and each part was predicted from a fit to the others. By predicted miss rate:

| predicted miss rate | datasets | predicted | observed | standard error |
| --- | --- | --- | --- | --- |
| 0%-1% | 340,306 | 0.72% | 0.92% | 0.02% |
| 1%-2% | 835,644 | 1.48% | 1.49% | 0.01% |
| 2%-3% | 734,365 | 2.47% | 2.46% | 0.02% |
| 3%-4% | 223,249 | 3.40% | 3.16% | 0.04% |
| 4%-5% | 102,207 | 4.46% | 4.14% | 0.06% |
| 5%-6% | 66,654 | 5.45% | 4.87% | 0.08% |
| 6%-8% | 75,133 | 6.89% | 6.18% | 0.09% |
| 8%-12% | 73,352 | 9.75% | 8.87% | 0.10% |
| 12%-20% | 65,520 | 15.42% | 15.95% | 0.14% |
| 20%-40% | 54,278 | 27.86% | 30.12% | 0.20% |
| 40%-100% | 15,445 | 48.60% | 49.27% | 0.40% |

Between 2% and 12%, the range the rule depends on, predictions are within 0.9 percentage points of the observed rates. Around the 5% target the model predicts slightly more misses than occur, which errs toward caution.

## 4. Replicated cells: a direct check where it matters

Most draws sit at their own setting, which lets the model borrow strength across settings but leaves it to the model to say what happens at any one of them. To check the model where the rule's boundaries are decided, fixed settings were each simulated up to 1,000 times: worst-case shapes at the edges of the admitted region, at large samples and at high imbalance.

| cell | family | shape | AUC | positives | negatives | datasets | observed miss rate (95% interval) | model's best estimate | model's P(miss rate > 5%) | routed to |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | heteroscedastic Gaussian | 0.2 | 0.750 | 120 | 120 | 1,000 | 6.1% (4.8%-7.8%) | 6.2% | 100.0% | hybrid |
| 1 | heteroscedastic Gaussian | 0.2 | 0.924 | 420 | 420 | 1,000 | 5.5% (4.2%-7.1%) | 5.9% | 100.0% | hybrid |
| 2 | heteroscedastic Gaussian | 0.2 | 0.830 | 320 | 160 | 1,000 | 7.3% (5.8%-9.1%) | 7.0% | 100.0% | hybrid |
| 3 | heteroscedastic Gaussian | 0.3 | 0.850 | 640 | 160 | 1,000 | 5.2% (4.0%-6.8%) | 5.6% | 99.6% | hybrid |
| 4 | heteroscedastic Gaussian | 2.24 | 0.914 | 480 | 1,920 | 1,000 | 4.3% (3.2%-5.7%) | 5.4% | 98.0% | hybrid |
| 5 | heteroscedastic Gaussian | 2.24 | 0.862 | 420 | 3,780 | 1,000 | 5.6% (4.3%-7.2%) | 5.3% | 98.3% | hybrid |
| 6 | heteroscedastic Gaussian | 2.24 | 0.902 | 1,100 | 9,900 | 1,000 | 5.4% (4.2%-7.0%) | 5.2% | 83.5% | hybrid |
| 7 | heteroscedastic Gaussian | 2.24 | 0.862 | 550 | 10,450 | 1,000 | 5.2% (4.0%-6.8%) | 5.3% | 78.4% | hybrid |
| 8 | heteroscedastic Gaussian | 2.24 | 0.924 | 3,300 | 62,700 | 500 | 5.0% (3.4%-7.3%) | 5.2% | 62.0% | hybrid |
| 9 | heteroscedastic Gaussian | 0.3 | 0.772 | 945 | 105 | 1,000 | 3.6% (2.6%-4.9%) | 5.0% | 46.8% | hybrid |
| 10 | heteroscedastic Gaussian | 5 | 0.792 | 6,080 | 320 | 1,000 | 2.6% (1.8%-3.8%) | 3.0% | 0.0% | hybrid |
| 11 | Student-t location shift | 1.1 | 0.705 | 27,000 | 3,000 | 1,000 | 4.4% (3.3%-5.9%) | 3.4% | 0.0% | unfloored |
| 12 | Student-t location shift | 1.1 | 0.705 | 36,100 | 1,900 | 1,000 | 2.5% (1.7%-3.7%) | 3.6% | 0.1% | unfloored |
| 13 | Student-t location shift | 1.1 | 0.750 | 62,700 | 3,300 | 1,000 | 3.9% (2.9%-5.3%) | 3.5% | 0.1% | unfloored |
| 14 | Student-t location shift | 4.7 | 0.924 | 34,800 | 8,700 | 1,000 | 3.1% (2.2%-4.4%) | 4.2% | 3.1% | hybrid |
| 15 | Student-t location shift | 3.8 | 0.924 | 60,000 | 15,000 | 1,000 | 3.7% (2.7%-5.1%) | 4.4% | 7.8% | hybrid |
| 16 | Student-t location shift | 3.8 | 0.924 | 40,000 | 20,000 | 1,000 | 4.6% (3.5%-6.1%) | 4.4% | 4.9% | unfloored |
| 17 | Student-t location shift | 3.8 | 0.914 | 20,000 | 20,000 | 1,000 | 5.1% (3.9%-6.6%) | 4.0% | 0.2% | unfloored |
| 18 | heteroscedastic Gaussian | 5 | 0.550 | 20,000 | 80,000 | 500 | 4.2% (2.8%-6.3%) | 4.8% | 35.1% | unfloored |
| 19 | heteroscedastic Gaussian | 5 | 0.550 | 5,000 | 45,000 | 1,000 | 4.3% (3.2%-5.7%) | 4.1% | 5.3% | unfloored |
| 20 | heteroscedastic Gaussian | 5 | 0.550 | 20,000 | 40,000 | 1,000 | 3.8% (2.8%-5.2%) | 3.9% | 0.3% | unfloored |
| 21 | heteroscedastic Gaussian | 5 | 0.550 | 20,000 | 20,000 | 1,000 | 3.2% (2.3%-4.5%) | 3.2% | 0.0% | unfloored |
| 22 | heteroscedastic Gaussian | 0.2 | 0.825 | 210 | 210 | 2,000 | 5.6% (4.7%-6.7%) | 5.1% | 80.3% | hybrid |
| 23 | heteroscedastic Gaussian | 0.2 | 0.800 | 630 | 210 | 2,000 | 4.9% (4.0%-5.9%) | 4.5% | 1.7% | hybrid |
| 24 | heteroscedastic Gaussian | 0.2 | 0.800 | 1,000 | 250 | 2,000 | 4.8% (3.9%-5.8%) | 3.7% | 0.0% | hybrid |
| 25 | heteroscedastic Gaussian | 0.3 | 0.810 | 420 | 210 | 2,000 | 2.6% (2.0%-3.4%) | 3.5% | 0.0% | hybrid |
| 0 | heteroscedastic Gaussian | 0.2 | 0.820 | 300 | 300 | 1,000 | 4.2% (3.1%-5.6%) | 3.8% | 0.0% | unfloored |
| 1 | heteroscedastic Gaussian | 0.2 | 0.800 | 600 | 300 | 1,000 | 3.6% (2.6%-4.9%) | 3.5% | 0.0% | unfloored |
| 2 | heteroscedastic Gaussian | 1.8 | 0.890 | 500 | 500 | 1,000 | 1.7% (1.1%-2.7%) | 2.0% | 0.0% | unfloored |
| 3 | heteroscedastic Gaussian | 1.8 | 0.875 | 500 | 1,000 | 1,000 | 2.2% (1.5%-3.3%) | 2.6% | 0.0% | unfloored |
| 4 | heteroscedastic Gaussian | 1.8 | 0.835 | 400 | 1,600 | 1,000 | 2.8% (1.9%-4.0%) | 3.1% | 0.0% | unfloored |
| 5 | heteroscedastic Gaussian | 0.5 | 0.920 | 700 | 700 | 1,000 | 2.7% (1.9%-3.9%) | 2.1% | 0.0% | unfloored |
| 6 | Student-t location shift | 2 | 0.865 | 400 | 400 | 1,000 | 2.1% (1.4%-3.2%) | 2.2% | 0.0% | unfloored |
| 7 | Student-t location shift | 6 | 0.940 | 1,000 | 1,000 | 1,000 | 3.4% (2.4%-4.7%) | 2.7% | 0.0% | unfloored |
| 8 | Student-t location shift | 6 | 0.920 | 1,500 | 3,000 | 1,000 | 2.6% (1.8%-3.8%) | 3.5% | 0.0% | unfloored |
| 9 | Student-t location shift | 9 | 0.945 | 1,900 | 1,900 | 1,000 | 1.9% (1.2%-2.9%) | 2.6% | 0.0% | unfloored |
| 10 | heteroscedastic Gaussian | 0.2 | 0.860 | 300 | 300 | 1,000 | 4.2% (3.1%-5.6%) | 4.6% | 1.7% | hybrid |
| 11 | heteroscedastic Gaussian | 1.8 | 0.925 | 500 | 500 | 1,000 | 2.0% (1.3%-3.1%) | 2.0% | 0.0% | hybrid |
| 12 | heteroscedastic Gaussian | 1.8 | 0.870 | 400 | 1,600 | 1,000 | 4.7% (3.6%-6.2%) | 3.5% | 0.0% | hybrid |
| 13 | Student-t location shift | 2 | 0.900 | 400 | 400 | 1,000 | 2.6% (1.8%-3.8%) | 2.7% | 0.0% | hybrid |
| 14 | Student-t location shift | 6 | 0.965 | 1,000 | 1,000 | 1,000 | 3.6% (2.6%-4.9%) | 3.4% | 0.0% | hybrid |
| 15 | heteroscedastic Gaussian | 0.2 | 0.600 | 120 | 120 | 1,000 | 3.7% (2.7%-5.1%) | 4.4% | 0.3% | hybrid |

38 of 42 cells' 95% intervals contain the model's best estimate; the exception is cell 9 (observed fewer misses than predicted), cell 24 (observed more misses than predicted), cell 25 (observed fewer misses than predicted), cell 12 (observed more misses than predicted). Significantly above 5%: cell 2, which the rule sends to the hybrid. All 10 cells whose best estimate exceeds 5% are routed to the hybrid.

## 5. Deriving the rule

### 5.1 Which settings are unsafe

The model is evaluated on a grid of settings: smaller class 10-20,000 (log scale), AUC 0.55-0.99 (probit scale) and class ratios 1, 1.5, 2, 2.33, 3, 4, 6, 9, 13, 19. At each setting it takes the worst case over both families, their shapes and which class is the minority. A setting is *unsafe* if the probability that this worst-case miss rate exceeds 5% is above 10%. Requiring a probability, not only a best estimate, below the target keeps the rule out of regions the data cannot yet vouch for.

72.1% of the grid is unsafe. The rule must exclude every unsafe setting with a larger class of at most 10,000 (54.7% of the grid). Beyond that size the simulated data are sparse, Section 1 shows the floor buys no width there and costs far more compute, and the unsafe settings mostly reflect uncertainty about miss rates just below 5%. Section 5.5 checks the rule there against the replicated cells.

### 5.2 Choosing the rule

Candidate rules are conjunctions of simple checks: a minimum on the smaller class, a cap on the class ratio, a *corner* check that the AUC is low enough for the sample size, and a *ceiling* on the AUC that may fall with imbalance. For every combination the thresholds are set to capture as many safe settings with a larger class of at most 10,000 as possible without admitting an unsafe setting, then rounded on the safe side. Settings admitted beyond that size earn nothing, because they are not held to the test; among rules that capture equally, the one admitting fewer settings there with a best estimate above 5% wins. The best rule for each number of checks:

| checks | rule | safe settings captured | grid share | admitted with mean miss rate > 5%, n_max > 10,000 | most parsimonious |
| --- | --- | --- | --- | --- | --- |
| 1 | n_min * (1 - AUC)^1.5 >= 52 | 63.4% | 30.2% | 509 |  |
| 2 | 1 - AUC >= 0.057 * ratio^0.5 and n_min * (1 - AUC)^1 / ratio^0.167 >= 47 | 80.4% | 27.6% | 75 | yes |
| 3 | n_min >= 160 and 1 - AUC >= 0.043 * ratio^0.5 and n_min * (1 - AUC)^1.25 / ratio^0.333 >= 30 | 80.3% | 29.6% | 128 |  |

The most parsimonious rule is the one with the fewest checks that captures within 1 percentage point of the best rule's share of the safe settings: `1 - AUC >= 0.057 * ratio^0.5 and n_min * (1 - AUC)^1 / ratio^0.167 >= 47`. The recommended rule, `n_min >= 150 and n_min * (1 - AUC)^1 / ratio^0.167 >= 50 and 1 - AUC >= 0.05 * ratio^0.5`, has the same shape with round constants, a floor on the smaller class and a corner count that rises mildly with imbalance. It captures 81.3% of the safe settings and admits 101 settings with a best estimate above 5% beyond a larger class of 10,000. The alternative rule, `n_min * (1 - AUC)^1 >= 55 and 1 - AUC >= 0.057 * ratio^0.5`, captures 80.9% and admits 75 there.

### 5.3 What each check guards against

Each check is credited with the unsafe settings that it alone excludes. Each turns out to bound one failure mechanism, identified by the family, minority class and shape at which the worst case occurs:

| check | unsafe settings | smaller class | AUC | class ratio | worst family | minority class | typical worst shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| n_min >= 150 | 0 | nan | nan | nan | nan | nan | nan |
| n_min * (1 - AUC)^1 / ratio^0.167 >= 50 | 415 | 159-833 | 0.550-0.949 | 1-19 | heteroscedastic Gaussian | negative | sigma ratio (positive / negative) 0.2 |
| 1 - AUC >= 0.05 * ratio^0.5 | 359 | 479-8,728 | 0.829-0.990 | 1-19 | Student-t location shift | positive | degrees of freedom 4.7 |
| several checks | 8904 | 10-5,022 | 0.550-0.990 | 1-19 | Student-t location shift | positive | degrees of freedom 1.1 |

The last row counts settings that more than one check excludes; they lie deep inside the unsafe region and do not bear on any one check.

### 5.4 Sensitivity, and the previous rule

The most parsimonious rule the search finds at each assurance level, and the recommended, alternative and previous rules judged by the 90% test:

| rule | checks | safe settings captured | grid share | unsafe settings admitted | worst mean miss rate, n_max <= 10,000 | worst P(miss rate > 5%), n_max <= 10,000 | admitted with mean miss rate > 5%, n_max > 10,000 | worst mean miss rate, n_max > 10,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recommended, judged at 90% | n_min >= 150 and n_min * (1 - AUC)^1 / ratio^0.167 >= 50 and 1 - AUC >= 0.05 * ratio^0.5 | 81.3% | 28.8% | 0 | 4.74% | 9.5% | 101 | 5.61% |
| searched at 80% assurance | n_min >= 160 and 1 - AUC >= 0.042 * ratio^0.5 and n_min * (1 - AUC)^1.5 / ratio^0.167 >= 20 | 83.1% | 30.6% | 0 | 4.75% | 10.3% | 132 | 5.70% |
| searched at 90% assurance | 1 - AUC >= 0.057 * ratio^0.5 and n_min * (1 - AUC)^1 / ratio^0.167 >= 47 | 80.4% | 27.6% | 0 | 4.63% | 9.5% | 75 | 5.48% |
| searched at 95% assurance | n_min >= 160 and n_max / n_min <= 13 and 1 - AUC >= 0.044 * ratio^0.5 and n_min * (1 - AUC)^1.25 / ratio^0.333 >= 30 | 79.9% | 27.8% | 0 | 4.54% | 3.5% | 92 | 5.70% |
| previous, judged at 90% | n_min >= 250 and n_max / n_min <= 6 and n_min * (1 - AUC)^2.5 >= 3.7 | 64.9% | 24.2% | 0 | 4.65% | 4.0% | 164 | 6.18% |
| alternative, judged at 90% | n_min * (1 - AUC)^1 >= 55 and 1 - AUC >= 0.057 * ratio^0.5 | 80.9% | 27.8% | 6 | 4.67% | 17.1% | 75 | 5.48% |

The searched rule's checks change with the assurance level.

### 5.5 Beyond a larger class of 10,000

The rule admits 2,114 grid settings there, 1,010 of them unsafe by the test above. At 909 of those the best estimate is below 5% and only its uncertainty fails the test. The best estimate exceeds 5% at 101, all with a larger class of 52,256 or more, where it extends a rising trend beyond the data. The replicated cells in that range that the rule admits measure the band directly:

| cell | family | shape | AUC | positives | negatives | datasets | observed miss rate (95% interval) | model's best estimate | model's P(miss rate > 5%) | routed to |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | Student-t location shift | 1.1 | 0.705 | 27,000 | 3,000 | 1,000 | 4.4% (3.3%-5.9%) | 3.4% | 0.0% | unfloored |
| 12 | Student-t location shift | 1.1 | 0.705 | 36,100 | 1,900 | 1,000 | 2.5% (1.7%-3.7%) | 3.6% | 0.1% | unfloored |
| 13 | Student-t location shift | 1.1 | 0.750 | 62,700 | 3,300 | 1,000 | 3.9% (2.9%-5.3%) | 3.5% | 0.1% | unfloored |
| 16 | Student-t location shift | 3.8 | 0.924 | 40,000 | 20,000 | 1,000 | 4.6% (3.5%-6.1%) | 4.4% | 4.9% | unfloored |
| 17 | Student-t location shift | 3.8 | 0.914 | 20,000 | 20,000 | 1,000 | 5.1% (3.9%-6.6%) | 4.0% | 0.2% | unfloored |
| 18 | heteroscedastic Gaussian | 5 | 0.550 | 20,000 | 80,000 | 500 | 4.2% (2.8%-6.3%) | 4.8% | 35.1% | unfloored |
| 19 | heteroscedastic Gaussian | 5 | 0.550 | 5,000 | 45,000 | 1,000 | 4.3% (3.2%-5.7%) | 4.1% | 5.3% | unfloored |
| 20 | heteroscedastic Gaussian | 5 | 0.550 | 20,000 | 40,000 | 1,000 | 3.8% (2.8%-5.2%) | 3.9% | 0.3% | unfloored |
| 21 | heteroscedastic Gaussian | 5 | 0.550 | 20,000 | 20,000 | 1,000 | 3.2% (2.3%-4.5%) | 3.2% | 0.0% | unfloored |

### 5.6 Safe settings the rule sends to the hybrid

Sending a safe setting to the hybrid costs width at small samples and compute at large ones (Section 1). A setting goes to the hybrid either because it is unsafe or because a few simple checks cannot carve it out from unsafe neighbours. The table splits the part of the grid each rule sends to the hybrid by its best estimate and by the probability that it is safe:

| rule | grid share sent to the hybrid | best estimate above 5% | best estimate at most 5% | safe with 80% confidence | safe with 90% confidence | of the 80%-safe, larger class above 10,000 |
| --- | --- | --- | --- | --- | --- | --- |
| recommended | 71.2% | 88.7% | 11.3% | 8.1% | 6.8% | 26.1% |
| previous | 75.8% | 82.9% | 17.1% | 13.6% | 12.1% | 25.9% |
| alternative | 72.2% | 87.7% | 12.3% | 8.8% | 7.5% | 32.1% |

**Where the slack is.** At each smaller class and class ratio, the largest AUC the recommended rule and the alternative rule admit, then the largest AUC up to which every setting is safe at 90% (`none` where the lowest AUC already fails). A † marks a larger class above 10,000, where rules are not held to the test:

| smaller class | 1 : 1 | 2 : 1 | 4 : 1 | 6 : 1 | 9 : 1 | 19 : 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | hybrid / hybrid / 0.550 | hybrid / hybrid / 0.550 | hybrid / hybrid / 0.604 | hybrid / hybrid / 0.630 | hybrid / hybrid / 0.656 | hybrid / hybrid / none |
| 250 | 0.800 / 0.780 / 0.829 | 0.776 / 0.780 / 0.811 | 0.748 / 0.780 / 0.829 | 0.730 / 0.780 / 0.829 | 0.712 / 0.780 / 0.811 | 0.673 / 0.752 / 0.750 |
| 500 | 0.900 / 0.890 / 0.902 | 0.888 / 0.890 / 0.902 | 0.874 / 0.886 / 0.890 | 0.865 / 0.860 / 0.862 | 0.850 / 0.829 / 0.846 | 0.782 / 0.752 / 0.811 |
| 1,000 | 0.950 / 0.943 / 0.949 | 0.929 / 0.919 / 0.933 | 0.900 / 0.886 / 0.914 | 0.877 / 0.860 / 0.890 | 0.850 / 0.829 / 0.876 | 0.782 / 0.752 / 0.577 † |
| 3,000 | 0.950 / 0.943 / 0.956 | 0.929 / 0.919 / 0.949 | 0.900 / 0.886 / 0.924 † | 0.877 / 0.860 / 0.902 † | 0.850 / 0.829 / 0.890 † | 0.782 / 0.752 / none † |
| 10,000 | 0.950 / 0.943 / 0.962 | 0.929 / 0.919 / 0.862 † | 0.900 / 0.886 / none † | 0.877 / 0.860 / none † | 0.850 / 0.829 / none † | 0.782 / 0.752 / none † |

A single corner check bounds `1 - AUC` by one power of the smaller class, a straight line on log scales. The safe limit is not straight: it rises quickly with the smaller class at small samples and levels off at large ones. A corner check with a ceiling follows that bend, which is why the search offers the ceiling; the rest of the slack lies in thin slivers beside unsafe settings, which no few checks can follow.

**Recommended rule** (`n_min >= 150 and n_min * (1 - AUC)^1 / ratio^0.167 >= 50 and 1 - AUC >= 0.05 * ratio^0.5`). The largest connected regions it sends to the hybrid that are safe with 80% confidence (settings are connected if they differ by one step of the grid in the smaller class, the AUC or the class ratio):

| region | settings | grid share | smaller class | larger class | AUC | class ratio | worst family | minority class | typical worst shape | best estimate | safe at 90% | sent to the hybrid by | draws at the hardest setting | CPU-hours there |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 166 | 0.9% | 79-276 | 715-5,238 | 0.550-0.811 | 9-19 | heteroscedastic Gaussian | negative | 1.83 | 3.21%-4.77% | 80.1% | `n_min * (1 - AUC)^1 / ratio^0.167 >= 50` (100%) | 6,416 | 2.3 |
| 2 | 143 | 0.8% | 91-276 | 314-1,654 | 0.550-0.846 | 3-6 | heteroscedastic Gaussian | negative | 0.2 | 2.89%-4.80% | 94.4% | `n_min * (1 - AUC)^1 / ratio^0.167 >= 50` (99%) | 10,708 | 1.0 |
| 3 | 115 | 0.7% | 105-276 | 105-643 | 0.550-0.846 | 1-2.33 | heteroscedastic Gaussian | negative | 0.2 | 3.56%-4.85% | 92.2% | `n_min * (1 - AUC)^1 / ratio^0.167 >= 50` (88%) | 17,131 | 1.0 |
| 4 | 101 | 0.6% | 3,317-8,728 | 3,317-20,365 | 0.924-0.962 | 1-2.33 | heteroscedastic Gaussian | positive | 1.83 | 3.78%-4.71% | 89.1% | `1 - AUC >= 0.05 * ratio^0.5` (100%) | 4,038 | 11.1 |
| 5 | 91 | 0.5% | 1,098-2,889 | 9,883-41,637 | 0.792-0.890 | 9-19 | Student-t location shift | negative | 5.74 | 3.71%-4.80% | 71.4% | `1 - AUC >= 0.05 * ratio^0.5` (100%) | 9,441 | 16.5 |
| 6 | 69 | 0.4% | 1,098-2,889 | 1,647-6,741 | 0.924-0.962 | 1-2.33 | Student-t location shift | positive | 4.67 | 3.74%-4.77% | 89.9% | `1 - AUC >= 0.05 * ratio^0.5` (100%) | 7,353 | 4.8 |

A second clause admitted beside the rule (`rule or clause`) can route part of this without loosening the rule's checks. Searched like the rule over the settings it sends to the hybrid, and held to the test at every class size:

| when | clause | grid share added | settings needing draws | draws at the hardest setting | CPU-hours there |
| --- | --- | --- | --- | --- | --- |
| now, at 90% | n_min >= 130 and n_max / n_min <= 9 and 1 - AUC >= 0.059 * ratio^0.5 and n_min * (1 - AUC)^1 >= 43 | 1.6% | 0 | — | — |
| after draws lift 80%-safe settings to 90% | n_min >= 130 and n_max / n_min <= 9 and 1 - AUC >= 0.059 * ratio^0.5 and n_min * (1 - AUC)^1 >= 43 | 1.6% | 0 | — | — |

**Alternative rule** (`n_min * (1 - AUC)^1 >= 55 and 1 - AUC >= 0.057 * ratio^0.5`). The largest connected regions it sends to the hybrid that are safe with 80% confidence (settings are connected if they differ by one step of the grid in the smaller class, the AUC or the class ratio):

| region | settings | grid share | smaller class | larger class | AUC | class ratio | worst family | minority class | typical worst shape | best estimate | safe at 90% | sent to the hybrid by | draws at the hardest setting | CPU-hours there |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 133 | 0.8% | 3,317-8,728 | 3,317-20,365 | 0.914-0.962 | 1-2.33 | Student-t location shift | negative | 4.67 | 3.65%-4.71% | 91.0% | `1 - AUC >= 0.057 * ratio^0.5` (100%) | 4,038 | 11.1 |
| 2 | 120 | 0.7% | 1,098-2,889 | 9,883-41,637 | 0.772-0.890 | 9-19 | Student-t location shift | negative | 5.74 | 3.58%-4.80% | 76.7% | `1 - AUC >= 0.057 * ratio^0.5` (100%) | 9,441 | 16.5 |
| 3 | 114 | 0.6% | 105-276 | 105-643 | 0.550-0.846 | 1-2.33 | heteroscedastic Gaussian | negative | 0.2 | 3.68%-4.85% | 92.1% | `n_min * (1 - AUC)^1 >= 55` (100%) | 17,131 | 1.0 |
| 4 | 110 | 0.6% | 91-276 | 314-1,654 | 0.550-0.846 | 3-6 | heteroscedastic Gaussian | negative | 0.2 | 3.33%-4.80% | 92.7% | `n_min * (1 - AUC)^1 >= 55` (100%) | 10,708 | 1.0 |
| 5 | 103 | 0.6% | 79-276 | 715-5,238 | 0.550-0.811 | 9-19 | heteroscedastic Gaussian | negative | 1.83 | 3.26%-4.77% | 73.8% | `n_min * (1 - AUC)^1 >= 55` (99%) | 6,416 | 2.3 |
| 6 | 101 | 0.6% | 1,098-2,889 | 1,098-6,741 | 0.914-0.962 | 1-2.33 | Student-t location shift | positive | 4.67 | 3.54%-4.77% | 93.1% | `1 - AUC >= 0.057 * ratio^0.5` (100%) | 7,353 | 4.8 |

A second clause admitted beside the rule (`rule or clause`) can route part of this without loosening the rule's checks. Searched like the rule over the settings it sends to the hybrid, and held to the test at every class size:

| when | clause | grid share added | settings needing draws | draws at the hardest setting | CPU-hours there |
| --- | --- | --- | --- | --- | --- |
| now, at 90% | n_max / n_min <= 6 and 1 - AUC >= 0.059 * ratio^0.5 and n_min * (1 - AUC)^1 >= 45 | 1.1% | 0 | — | — |
| after draws lift 80%-safe settings to 90% | n_min >= 130 and n_max / n_min <= 6 and 1 - AUC >= 0.059 * ratio^0.5 and n_min * (1 - AUC)^1 >= 43 | 1.1% | 0 | — | — |

*Sent to the hybrid by* lists the checks that at least half of a region fails, with the share failing. *Draws at the hardest setting* is a rough count of the effective draws the region's least certain setting still needs for 90% assurance, treating its posterior as binomial at the best estimate; draws nearby inform it too, so this is a guide to the information required rather than a design. Regions whose settings are mostly safe at 90% already need only a different rule; the rest need draws first.

## 6. Model-free check: the simulated datasets the rule admits

The simulated datasets inside the recommended rule, grouped by family, class ratio and third of the family's shape range (on a log scale). Each group pools easier and harder shapes, so this confirms the rule rather than testing its worst case, which is what the model is for.

| family | class ratio | shape | datasets | miss rate | 95% upper bound |
| --- | --- | --- | --- | --- | --- |
| heteroscedastic Gaussian | 1-2.33 | sigma ratio (positive / negative) 0.2-0.58 | 65,610 | 2.23% | 2.34% |
| heteroscedastic Gaussian | 1-2.33 | sigma ratio (positive / negative) 0.58-1.7 | 84,601 | 2.16% | 2.26% |
| heteroscedastic Gaussian | 1-2.33 | sigma ratio (positive / negative) 1.7-5 | 85,460 | 2.33% | 2.43% |
| heteroscedastic Gaussian | 2.33-6 | sigma ratio (positive / negative) 0.2-0.58 | 994 | 2.72% | 3.92% |
| heteroscedastic Gaussian | 2.33-6 | sigma ratio (positive / negative) 0.58-1.7 | 806 | 2.61% | 3.95% |
| heteroscedastic Gaussian | 2.33-6 | sigma ratio (positive / negative) 1.7-5 | 2,351 | 3.28% | 4.07% |
| heteroscedastic Gaussian | 6-19 | sigma ratio (positive / negative) 0.2-0.58 | 64,868 | 2.41% | 2.53% |
| heteroscedastic Gaussian | 6-19 | sigma ratio (positive / negative) 0.58-1.7 | 33,731 | 2.49% | 2.66% |
| heteroscedastic Gaussian | 6-19 | sigma ratio (positive / negative) 1.7-5 | 25,807 | 3.03% | 3.25% |
| Student-t location shift | 1-2.33 | degrees of freedom 1.1-3.3 | 88,370 | 2.28% | 2.39% |
| Student-t location shift | 1-2.33 | degrees of freedom 3.3-10 | 79,104 | 2.39% | 2.50% |
| Student-t location shift | 1-2.33 | degrees of freedom 10-30 | 66,961 | 2.18% | 2.30% |
| Student-t location shift | 2.33-6 | degrees of freedom 1.1-3.3 | 881 | 2.72% | 4.02% |
| Student-t location shift | 2.33-6 | degrees of freedom 3.3-10 | 899 | 3.34% | 4.72% |
| Student-t location shift | 2.33-6 | degrees of freedom 10-30 | 803 | 2.74% | 4.11% |
| Student-t location shift | 6-19 | degrees of freedom 1.1-3.3 | 31,260 | 2.58% | 2.76% |
| Student-t location shift | 6-19 | degrees of freedom 3.3-10 | 22,951 | 2.44% | 2.65% |
| Student-t location shift | 6-19 | degrees of freedom 10-30 | 19,521 | 2.42% | 2.65% |

Over all 674,978 datasets the miss rate is 2.35%. The highest among groups of at least 200 datasets is 3.34% (Student-t location shift, class ratio 2.33-6, degrees of freedom 3.3-10).

## 7. Figure

`surface.png` shows, for five class ratios, the worst-case best estimate of the miss rate (top row; blue below 5%, red above) and the probability that it exceeds 5% (bottom row). The black contour marks the 90% assurance boundary; the solid green line encloses the settings the recommended rule admits, the dashed line those of the previous rule and the dash-dot line those of the alternative rule, where there is one (Section 5.6). The dotted black line marks a larger class of 10,000, beyond which the rule is not held to the assurance test (Section 5.5), so the green line may cross the black contour to its right. The grey line marks the largest smaller class that can be simulated at that ratio.

## 8. Validation plan for the frontier-shaped rule

[`hybrid_band.md` §4.4](../../../stats/hybrid_band.md#44-auto-routing-between-the-unfloored-and-hybrid-bands) recommends `n_min >= 150 and n_min * (1 - AUC) >= 50 * ratio^(1/6) and 1 - AUC >= 0.05 * sqrt(ratio)`: a corner count for small samples and an AUC ceiling, falling with imbalance, for large ones. It was chosen from this study's fitted grid. Four questions remain before it can be relied on, and replicated cells answer each one directly. The plan costs about 41 CPU-hours, plus the hybrid's ELL calibrations in step 3.

Sections 1–7 above are generated by `auto_rule_surface.py`. If they recommend a different rule, they come from a fit that predates the current rule search, which scores rules by the safe settings they capture; `report` rewrites them.

**How the cells are run.** Steps 1–3 are paired (`--paired`). Each draw computes the unfloored band and the hybrid on one fiducial cloud at α of 0.01, 0.05, 0.10 and 0.20. It records each band's miss indicator, its area, and the FPR range of its violations. The unfloored band at α = 0.05 is bit-identical to an unpaired draw, so the draws also join the surface fit. One round therefore answers four questions:

- Is the unfloored band safe where the rule admits it?
- Does the hybrid fix the misses where the rule refuses?
- What does the floor cost in width?
- How does the frontier move with α?

Cells reuse a few class sizes so that ELL calibrations are shared. Shapes are each family's worst case at that size on the fitted grid, with the minority class set accordingly.

```
uv run python stats/experiments/auto_rule_surface.py run --cells data/results/auto_rule/cells_validation_frontier.csv --paired   # steps 1-2
uv run python stats/experiments/auto_rule_surface.py run --cells data/results/auto_rule/cells_validation_ceiling.csv --paired    # step 3
uv run python stats/experiments/auto_rule_surface.py run --cells data/results/auto_rule/cells_validation_large.csv
uv run python stats/experiments/auto_rule_surface.py fit
```

**Step 1: the rule's new admits (10 cells, about 5 CPU-hours, 1,000 draws each).**

- **What it tests.** The rule admits settings that the earlier two-check rule sent to the hybrid: a minority class of 280–1,900 and AUC 0.76–0.93, mostly near balance. These settings rest on the model and pooled draws alone.
- **The cells.** Each sits 0.01–0.02 in AUC inside the rule's limit:
  - Heteroscedastic σ₊/σ₋ of 0.2 (balanced, and with the negatives as the minority), 0.5 (balanced), and 1.8 (balanced, and with the positives as the minority at ratios 2 and 4).
  - Student-t with 2, 6 and 9 degrees of freedom, up to 1,900/1,900.
- **Pass.** No cell's 95% interval lies above 5%.
- **Fail.** A failing cell tightens the corner constant or the ratio exponent.
- **Result: pass** (round 8, `draws_round8.feather`). The unfloored band missed 1.7–4.2% across the 10 cells, and no interval lies above 5%.
  - The closest cell is σ₊/σ₋ = 0.2 at 300/300 and AUC 0.82: 4.2%, interval 3.0–5.6%.
  - Routed draw by draw on the empirical AUC, the worst cell misses 4.5% under the recommended rule.
  - The alternative two-check rule admits 5 of the 10 cells; the earlier two-check rule admits none.

**Step 2: just past the frontier (6 cells, about 2 CPU-hours, 1,000 draws each).**

- **What it tests.** The rule sends these cells to the hybrid, so the question is whether the hybrid actually lowers the miss rate there. This is criterion (b): route to the hybrid only where it makes a difference.
- **The cells.** Five mirror step 1, 0.03–0.04 in AUC past the limit. The sixth is the floor region: σ₊/σ₋ = 0.2 at 120/120 and AUC 0.60.
- **What to read.** Paired miss rates of the two bands, and the hybrid's area penalty.
  - Where the hybrid misses about as often as the unfloored band, routing there buys nothing.
  - If a cell shows that, the region needs a different remedy, not a stricter rule.
- **Result: the routing is justified** (round 8). Every rule considered sends all six cells to the hybrid. The unfloored band missed 2.0–4.7% there, none significantly above 5%.

  | Cell | Unfloored | Hybrid | Paired (McNemar) | Hybrid area / unfloored |
  |---|---|---|---|---|
  | σ₊/σ₋ 0.2, 300/300, AUC 0.86 | 4.2% | 2.6% | hybrid better, p = 0.004 | 1.09 |
  | σ₊/σ₋ 1.8, 400/1,600, AUC 0.87 | 4.7% | 3.1% | hybrid better, p = 0.001 | 0.99 |
  | Student-t 6, 1,000/1,000, AUC 0.965 | 3.6% | 1.7% | hybrid better, p < 0.001 | 1.00 |
  | σ₊/σ₋ 1.8, 500/500, AUC 0.925 | 2.0% | 1.4% | p = 0.07 | 1.05 |
  | Student-t 2, 400/400, AUC 0.90 | 2.6% | 3.1% | p = 0.33 | 0.99 |
  | σ₊/σ₋ 0.2, 120/120, AUC 0.60 (floor region) | 3.7% | 4.8% | hybrid worse, p = 0.02 | 1.11 |

  - Outside the floor region, the hybrid cut misses from 3.4% to 2.3% pooled, at a mean area penalty of 1–2% (1.10 at σ₊/σ₋ = 0.2). Medians below 1 come from the hybrid's iterative thinning.
  - In the floor region the hybrid misses at about nominal, 4.8%, and adds misses at FPR 0.14–0.15. The same holds in step 1's σ₊/σ₋ = 0.2 cells, where the hybrid missed 5.0% against the unfloored band's 3.6–4.2%. Neither band exceeds 5% there, so routing is not unsafe. It buys no coverage at that shape.
  - **Other levels.** Every cell stays below nominal at α = 0.10 (at most 8.1%) and 0.20 (at most 15.6%). At α = 0.01 two cells reach 1.0% and 1.6%, so the frontier may need to tighten at small α.

**Step 3: the ceiling (8 cells, about 24 CPU-hours, 300–500 draws each).**

- **What it tests.** The ceiling is measured at balance up to 10,000 per class. Its fall with imbalance, and its level above a larger class of 10,000, rest on sparse data.
- **The cells.** Four pairs, each straddling the ceiling, one cell inside and one outside:
  - Student-t, 5 degrees of freedom, 10,000/10,000.
  - Student-t, 5 degrees of freedom, positives as the minority, 4,000/16,000.
  - Heteroscedastic σ₊/σ₋ = 2.24, positives as the minority, 2,000/18,000.
  - Student-t, 3.8 degrees of freedom, 20,000/20,000.
- **Why these cells.** The outside cells at ratios 4 and 9 are ones the earlier two-check rule admitted. They show whether the rule's caution there is warranted.
- **Two outcomes.**
  - The outside cells pass and the hybrid does not change their miss rate: the ceiling can be relaxed beyond a larger class of 10,000.
  - They fail and the hybrid fixes them: the ceiling stays.
- **Calibration cost.** The hybrid's ELL calibration at 10,000–20,000 per class takes minutes per class size and level in each worker. Cells reuse four class sizes to bound this. The table of precomputed levels in [`ell_band.md` §4.4](../../../stats/ell_band.md#44-warm-started-calibration-from-a-table-of-levels-proposed) would remove most of it.

**Step 4: beyond a larger class of 50,000 (4 cells, about 11 CPU-hours, 300 draws each, unpaired).**

- **What it tests.** The model's best estimate exceeds 5% at a larger class of 47,800 or more and class ratios of 3 or more, even at AUC 0.55. Its draws there are sparse. The replicated cells measured so far in that range missed at 2.5–5.1%. The likelier cause is the band's thinning at large samples rather than corner hooks.
- **The cells.**
  - Heteroscedastic σ₊/σ₋ = 5 at AUC 0.60, 3,000/57,000.
  - Student-t with 2 degrees of freedom at AUC 0.70, 5,000/50,000.
  - Heteroscedastic σ₊/σ₋ = 0.2 at AUC 0.65, 60,000/6,000.
  - Heteroscedastic σ₊/σ₋ = 2.24 at AUC 0.80, 10,000/60,000.
- **Why unpaired.** An ELL calibration at these sizes takes too long.
- **Outcome.** A failure here limits the unfloored band at very large samples, whatever the AUC. That would be a separate check on `n_max` in the rule.

**Without new draws.**

- **Routing on the empirical AUC, end to end.** Use the step 1–3 cells: route each draw by its empirical AUC, then score the band it reaches. This bounds the selection effect at the worst cells, not only in aggregate.
- **A slope-gated variant.** At a minority class of 150 or more, the observed binormal slope separates the extreme heteroscedastic shapes perfectly. No draw with σ₊/σ₋ of at most 0.5 or at least 2 has a slope in [0.6, 1.67]. Those shapes bind the frontier up to a minority class of about 1,000. Re-running `fit` with the heteroscedastic shape range narrowed to 0.6–1.67 gives the rule that would apply when the observed slope is in range.

## Appendix: best rule for every combination of checks

| checks | rule (exact thresholds) | safe settings captured | grid share |
| --- | --- | --- | --- |
| imbalance_corner + floor + ceiling | n_min >= 158.6 and 1 - AUC >= 0.04269 * ratio^0.5 and n_min * (1 - AUC)^1.25 / ratio^0.333 >= 29.07 | 82.2% | 30.1% |
| imbalance_corner + floor + ratio_cap + ceiling | n_min >= 158.6 and 1 - AUC >= 0.04269 * ratio^0.5 and n_min * (1 - AUC)^1.25 / ratio^0.333 >= 29.07 | 82.2% | 30.1% |
| imbalance_corner + ceiling | 1 - AUC >= 0.05641 * ratio^0.5 and n_min * (1 - AUC)^1 / ratio^0.167 >= 46.58 | 82.0% | 28.3% |
| imbalance_corner + ratio_cap + ceiling | 1 - AUC >= 0.05641 * ratio^0.5 and n_min * (1 - AUC)^1 / ratio^0.167 >= 46.58 | 82.0% | 28.3% |
| corner + ceiling | 1 - AUC >= 0.05641 * ratio^0.5 and n_min * (1 - AUC)^0.75 >= 87.65 | 79.4% | 27.7% |
| corner + floor + ceiling | 1 - AUC >= 0.05641 * ratio^0.5 and n_min * (1 - AUC)^0.75 >= 87.65 | 79.4% | 27.7% |
| corner + ratio_cap + ceiling | 1 - AUC >= 0.05641 * ratio^0.5 and n_min * (1 - AUC)^0.75 >= 87.65 | 79.4% | 27.7% |
| corner + floor + ratio_cap + ceiling | 1 - AUC >= 0.05641 * ratio^0.5 and n_min * (1 - AUC)^0.75 >= 87.65 | 79.4% | 27.7% |
| imbalance_corner + floor | n_min >= 209.1 and n_min * (1 - AUC)^2 / ratio^0.167 >= 9.238 | 79.1% | 33.3% |
| imbalance_corner + floor + ratio_cap | n_min >= 209.1 and n_min * (1 - AUC)^2 / ratio^0.167 >= 9.238 | 79.1% | 33.3% |
| corner + floor | n_min >= 209.1 and n_min * (1 - AUC)^2 >= 14.23 | 73.8% | 31.8% |
| corner + floor + ratio_cap | n_min >= 209.1 and n_min * (1 - AUC)^2 >= 14.23 | 73.8% | 31.8% |
| corner + ratio_cap | n_max / n_min <= 9 and n_min * (1 - AUC)^2 >= 18.76 | 66.6% | 26.2% |
| corner | n_min * (1 - AUC)^1.5 >= 51.22 | 64.1% | 30.4% |
| imbalance_corner + ratio_cap | n_max / n_min <= 9 and n_min * (1 - AUC)^2 / ratio^0.167 >= 18.75 | 61.7% | 24.8% |
| imbalance_corner | n_min * (1 - AUC)^2 / ratio^0.167 >= 20.97 | 61.3% | 27.3% |
| floor + ceiling | 1 - AUC >= 0.1089 * ratio^0.25 and n_min >= 417.4 | 54.0% | 21.0% |
| floor + ratio_cap + ceiling | 1 - AUC >= 0.1089 * ratio^0.25 and n_min >= 417.4 | 54.0% | 21.0% |
| ratio_cap | n_max / n_min <= 1 | 17.2% | 10.4% |
| floor + ratio_cap | n_max / n_min <= 1 | 17.2% | 10.4% |
| ratio_cap + ceiling | n_max / n_min <= 1 | 17.2% | 10.4% |
| ceiling | AUC <= 0.55 | 0.0% | 0.0% |
| floor | n_min >= 1.002e+04 | 0.0% | 7.6% |

Model length scales (positive corner, negative corner, AUC, shape): Student-t location shift [0.238, 0.284, 0.293, 0.24], amplitude 1.03; heteroscedastic Gaussian [0.196, 0.211, 1.011, 0.221], amplitude 1.29.
