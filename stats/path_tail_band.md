# Path-tail ROC bands

This develops the [proposal and measurements](next_method_ideas.md).
Write $n=n_0,m=n_1$. Use independent continuous samples, a fixed score
rule and the right-continuous ROC including $R(1)=1$. The same rank
experiment applies with independent random tie resolution and the
corresponding randomized ROC. All coverage below is simultaneous in
continuous FPR unless explicitly labeled pointwise.

**Prior work.** The two tails are zero-difference comparisons of
melded sign-test quantile brackets. At the median cut the calculation
coincides with the [bpcp implementation](https://github.com/cran/bpcp/blob/master/R/mdiffmedian.test.R)
of [Fay, Proschan and Brittain (2015)](https://doi.org/10.1111/biom.12231).
[Frey and Zhang (2024)](https://doi.org/10.1080/00031305.2023.2257253)
establish sharp one-sided undercoverage in quantile melding.
[The literature review, §H](literature_references.md) derives the
identity, reproduces their example and distinguishes the pointwise
problem from simultaneous calibration along an unknown curve.

**Calibration results.** The [rate note](path_tail_rate.md) treats
imbalance and the resolution of finite staircases. Two proposed proofs
address sharp asymptotic calibration under polynomial imbalance:
[unrestricted scores](path_tail_constant.md) and [concave ROCs](path_tail_concavity.md).
At equal sizes $n$ put $b=\log\log n$, $d=-\log(1-\alpha)/(4\log n)$.
The entries below are asymptotic equivalents of the maximal honest
deterministic cutoff in the respective class.

| Population class | Raw $A$ | Local $H$ or monotone $H^+$ |
|---|---:|---:|
| Unrestricted | $d/b^2$ | $d/b$ |
| Concave | $d/b$ | $d$ |

Changing score scale and restricting the population class have different
effects. Deep in the interior $H$ near its threshold behaves like
$g(A)$, so the larger local cutoff largely compensates for the scale
change. Concavity instead limits the number of dangerous bends.
These are strict continuum limits. Do not use this table as a numerical
calibration rule. Section 7 gives the local scores and their inversion.

## 1. Inversion and the order on paths

Let $p_i$ count positives before negative $i$ in descending scores,
$p_0=0,p_{n+1}=m$. With fresh independent $I\sim{\rm Bin}(n,t)$,
$J\sim{\rm Bin}(m,r)$ set
$$
 A_U=P(J\le p_{I+1}),\qquad A_L=P(J\ge p_I).
$$
Keep both inequalities $A_U,A_L\ge\ell$, $0<\ell\le1/2$.
The tails sum to at least one. By binomial coupling they vary in
opposite directions in each argument, so the accepted set at each
$t$ is a nonempty closed interval with nondecreasing edges. Use
inclusive tails even at atoms. At a level above one half verify
nonemptiness separately. To pin $L(1)=1$ retain the left limit for
continuum checks. Sampling edges and extending by opposite-side steps
can only increase coverage.

For fixed labels and fresh independent uniform order statistics,
the lower full-bracket endpoint is the positive order statistic at
index $p_I$ and the upper is the one at $p_{I+1}+1$, with zero and
one sentinels. Their probabilities of being at most and at least $r$
are $A_L,A_U$ respectively (including the sentinel cases).
Thus the inversion uses the entire completion bracket. No particular
interpolant needs to hit a plateau.

**An exact simultaneous bound from comparable paths.** Order paths
coordinatewise. At every true cut a fresh path $P'$ has
$P'_I\le J\le P'_{I+1}$ almost surely. Consequently
$$
 \inf_t A_U(t,R(t);p)\ge P_R(P'\le p),\qquad
 \inf_t A_L(t,R(t);p)\ge P_R(P'\ge p).
$$
Within any chain of possible observations the largest upper-rejected
path therefore accounts for less than $\ell$ total rejected mass in
that chain. Reverse the order for the other direction. A partition
into $w$ chains gives error at most $2w\ell$. In particular **if
either class has size one**, all paths are comparable. The level
$\alpha/2$ is honest without a shape restriction or calibration.
For $n=m=1$ the sharp worst error is $\ell$ as a supremum. On separation
only the lower edge can fail, on reverse separation only the upper.
Both paths cannot have mass below $\ell$. The [separation construction](frey_band.md)
with $r=0$ and $1-t$ just below $\ell$ approaches the bound.

For general sizes define $T_R(p)=\inf_t\min(A_U,A_L)$ along the truth.
Use the largest level with $P_R(T_R<\ell)\le\alpha$ subject to the cap.
This strict rejection convention avoids ambiguity at discrete quantiles.
A named-curve test at its own valid level gives an honest confidence set.
A common level must be safe for every curve of interest. Estimating
a curve from these same ranks and using its level has neither argument.

## 2. Sharp pointwise law and the staircase correction

Fix $(t,r)$ on the truth. Let $D,E$ be the observed class counts at
the cut, independent binomials with the same laws as $I,J$. Conditional
on them the smallest possible path has $p_i=0$ for $1\le i\le D$ and
$p_i=E$ thereafter through $n$. This puts negatives first on each
side of the cut. Therefore the exact minimum upper score is
$$
 B_U=P(I<D)P(J=0)+P(D\le I<n)P(J\le E)+P(I=n).
$$
The largest path puts positives first, giving the minimum lower score
$$
 B_L=P(I=0)+P(1\le I\le D)P(J\ge E)+P(I>D)P(J=m).
$$
Fresh probabilities treat $D,E$ as fixed. For interior $t,r$ the
upper extremizer is realized by descending blocks of negative,
positive, negative, positive mass $t,r,1-t,1-r$ within their classes.
For the lower extremizer the desired ordering puts positives of mass
$1-r$ immediately below the cut but above the remaining negatives.
To respect the right-continuous quantile, insert an arbitrarily small
negative mass just below the cut before those positives, taken from
the bottom block. Coupling costs at most $n$ times the moved mass.
Thus summing $1\{B_\bullet<\ell\}$ over the independent observed
counts gives the sharp directional supremum at an interior point.
The two extremizers need not agree.

Dropping sentinel improvements leaves products of independent valid
one-sided binomial p-values. Hence each directional error is at most
$g(\ell)=\ell(1-\log\ell)$, the CDF of a product of independent uniforms.
For fixed interior parameters and both sizes growing the binomial
atoms vanish, the p-values tend to independent uniforms and the sentinel
terms vanish. The logarithmic factor is unavoidable at an unrestricted
corner. A smooth calibration cannot be justified by pointwise uniformity.

**Calibration check.** At $n=m=20$ and $t=r=.5$ the upper
extremizer gives directional coverage .883388 at local level .05,
matching [Frey and Zhang](https://doi.org/10.1080/00031305.2023.2257253)
to their reported precision. Even at level .025 this becomes only
.926018. For a valid directional pointwise p-value use the inclusive
CDF of $B_U$ at the observed $A_U$, since the latter dominates the
former under the null. This transformation depends on both coordinates.
The corner argument below applies to the original scores. See
[literature §H.4](literature_references.md) for the distinction.

**Which corners matter?** On a flat segment the upper score is
smallest at its left end and the lower at its right limit. At a
vertical segment the upper is smallest at the top and lower at the
bottom. Check upper at every jump top and lower at every jump foot,
including a terminal jump's foot at $1-$ and omitting a nonexistent
left side at zero. The upper at $(1,1)$
is automatic. The lower at the end of a zero plateau can fail.
If there are $s\ge1$ jumps before one (count an initial atom),
there are at most $s$ upper and $s+1$ lower checks. Both the first
zero-height lower check and the terminal foot, when present, cost
at most $\ell$ each. At the first foot $E=0$ and the lower score
dominates $P_t(I\le D)$. At the terminal foot $D=n$ and it dominates
$P_r(J\ge E)$. These are valid individual binomial tails.
Omitting the first check for an initial atom and the terminal check
when the last height is already one leaves at most $2s-1$ other
checks. Consequently
$$
 P(\text{miss})\le\min\{1,(2s-1)g(\ell)+2\ell\}
 \le 2s\,g(\ell).
$$
The last inequality uses $2\ell\le g(\ell)$ for $\ell\le1/e$ and
is vacuous above that range. With no jump before one, only the
terminal foot needs consideration. A finite FPR mesh approaching
one can miss a terminal violation.

The probe's “one step” has height .5 after .5 and a terminal jump.
It differs from the [pure step](fiducial_band_theory.md) reaching one
immediately. For the latter the two tests are exactly
$P_q(I\ge D)\ge\ell$ and $P_q(I\le D)\ge\ell$, giving Clopper–Pearson.
On the separated path the lower edge is the [sharp frontier](frey_band.md)
with $\ell$ substituted for $\alpha$.

### Exact calibration on the probe's one-step family

For $R(t)=w1\{t\ge q\}$ before one, with $0<q,w<1$, draw independent
$D\sim{\rm Bin}(n,q),E\sim{\rm Bin}(m,w)$. The path consists of
$D$ zeros then $n-D$ copies of $E$ between the sentinels. At the top
the upper score equals $B_U$ above with $t=q,r=w$. The two lower scores
are $P_q(I\le D)$ at the foot (replace by one if $E=0$) and
$P_w(J\ge E)$ at the terminal left limit (replace by one if $D=n$).
These follow by substituting the two path values. Sum the joint count
mass wherever all three pass. This costs $(n+1)(m+1)$ terms without
a simulation or FPR mesh.

For $q=w=.5$ the resulting continuum coverages are below. The normal
scores are the **rounded** diagonal values in the probe logs. The
entries use direct binomial sums in floating point.

| Per class | $z$ | At $\ell=\Phi(-z)$ | At $\ell=.01$ |
|---:|---:|---:|---:|
| 50 | 2.09 | .901113 | .946893 |
| 300 | 2.58 | .964615 | .934616 |
| 1000 | 2.71 | .973798 | .931216 |

Thus even this small family rules out a 95% guarantee at the first
listed cutoff. Near a count atom, rounding $z$ can affect coverage.

There is a simple limiting law at fixed $q,w,\ell$. As both sizes grow
the three scores converge jointly to $(UV,1-U,1-V)$ with independent
uniforms $U,V$. This follows from the vanishing binomial atoms and
sentinel probabilities. Boundaries have zero limiting probability.
Writing $b=1-\ell$, the coverage limit is
$$
 \int_{\ell/b}^b (b-\ell/u)\,du
 =b^2-\ell-\ell\log(b^2/\ell)
$$
when $\ell<b^2$, and zero otherwise. At .01 it is about .9243.
The direction imbalance comes from one product tail competing with two
ordinary tails, all driven by the same two random variables.

## 3. Worst-case reduction with an explicit error budget

Let $W(\ell)$ be the supremum of strict miss probability over all ROCs,
$W_s$ its restriction to at most $s$ atoms including the terminal atom if present.
For any integer $K\ge1$ write $N={n+m\choose n}$. Then
$$
 W_{K+N+1}(\ell)\le W(\ell)\le W_{K+N+1}(\ell)+nm/K.
$$
In particular the unrestricted supremum equals the supremum over
finite staircases **at exactly the same level**, even at atoms of
the score law.

*Proof.* For each failing label path select one true cut witnessing
strict failure. An infimum below the level has an actual witness.
Adjoin these at most $N$ locations to the uniform $K$-interval grid.
Round every positive placement $1-F(Y)$ upward to the next mesh
point, keeping equality fixed. All CDF values at the selected cuts
are preserved. The rounded ROC is attainable using uniform negatives
and continuous positive blocks in gaps of the negative support, one
gap per atom with intervening negative masses given by mesh differences.
A path changes only if some negative lies between an original and
rounded placement, probability at most $nm/K$ by conditioning and
union. Unchanged failing paths still fail. Take suprema. This avoids
interchanging the order of a worst case and a limit. It gives no
small universal bound on the necessary number of steps.

**Small-sample certification.** For fixed atom locations and masses,
enumerate multinomial negative counts between jumps and positive counts
at jumps, independently. Interleave the blocks and sum their probability
products over paths failing a corner check. All probabilities and checks
are polynomial in locations and masses. For rational level and target
the existence of a staircase of bounded size exceeding the target is
therefore a finite real polynomial feasibility question (enumerate
strict failure patterns, allowing zero masses by deleting them).
Together with the display this gives arbitrarily tight decisions away
from equality, albeit at prohibitive cost.

A cheaper bracketing alternative rounds only to the uniform mesh. Let
$V_K$ maximize over arbitrary masses there. Coupling as above and
$|A_\bullet(t,r)-A_\bullet(t',r)|\le n|t-t'|$ give
$$
 V_K(\ell)\le W(\ell)\le V_K(\ell+n/K)+nm/K .
$$
Indeed for an upper miss use the grid point just to the right, whose
height is at least the witness height. For a lower miss use the point
to the left. The Lipschitz bound follows by coupling all negative
Bernoulli trials. The shifted level can be used as a rejection test
even above one half. No continuity in level is presumed. For gridded
heights one can round each CDF value down to multiples of $1/H$,
keeping the final one fixed. Add $m/H$ to the level and $nm/H$ to
the probability bound by coupling positive quantiles and conditioning
on each uniform negative. This version needs only finite enumeration.

**Even smooth curves suffice for the supremum.** At fixed finite sizes
replace each atom by a smooth density bump within distance $\eta$,
one-sided at endpoints, and mix in weight $\eta$ of uniform placements.
The path changes with probability at most $nm\eta+m\eta$ by coupling.
At each jump use the end of its bump for the upper check and the start
for the lower. Both coordinates converge to their required corner.
Every strict violation survives for all sufficiently small $\eta$ since
there are finitely many paths. Uniform negatives realize these smooth
ROCs with strictly positive slopes. Thus restricting only to smoothness
and positive slope leaves $W$ unchanged. Quantitative derivative or
shape restrictions are needed to separate worst cases.

## 4. Why logit staircases are dangerous

The following fixed-spacing argument isolates the product-tail effect.
The [denser staircase and matching sufficiency proof](path_tail_rate.md)
sharpen this bound by another factor of $\log\log h$ and establish
the worst-case order for polynomial imbalance. First consider the
simpler necessary scale for **any** common honest cutoff.
Let $h=\min(n,m)\to\infty$ and fix $0<\alpha<1$. Then
$$
 \ell_{\rm honest}=O_\alpha(1/(\log h\,\log\log h)).
$$
This is an upper bound on the admissible tail level. It does not show
that this order is sufficient. The proof uses only upper misses on a
single family, with no search over data.

**Construction.** At $q_i=2^i/\sqrt h$ for $i=0,\ldots,s-1$ up to
$1/2$, jump to height $q_i$, then jump to one at one. Thus
$s\asymp\log h$. Let $D_i,E_i$ count observed negative and positive
uniform pivots up to $q_i$ (generate positive placements by inverse
CDF). At the top of jump $i$ put
$$
 Z_i=P_{q_i}(I\ge D_i)P_{q_i}(J\le E_i).
$$
With probability $1-O(s e^{-c\sqrt h})$ simultaneously,
$$
 Z_i\le A_U(q_i,q_i)\le Z_i+C e^{-c\sqrt h}
$$
for absolute positive constants. To see this, let each observed and
fresh count differ from its mean by at most one eighth of that mean
at each cut. Multiplicative binomial concentration gives the stated
exception probability for the observed counts and the same bound per
cut for fresh counts. On this event $I$ is strictly between the
previous and next observed negative counts (use zero and $n$ at
the ends). If $I\ge D_i$ the next negative has exactly $E_i$
positives above it. Otherwise it has at most the preceding positive
count, strictly below $J$. Thus the fresh event agrees with the
product event except on the fresh exceptional set. The lower inequality
holds without concentration by monotonicity.

**How often are products small?** Each inclusive p-value differs from
a uniform randomized within its atom by at most the largest binomial
mass, $O(h^{-1/4})$ by Stirling since the variances exceed a constant
times $\sqrt h$. Independent randomization in each class therefore gives
$g(x-O(h^{-1/4}))\le P(Z_i<x)\le g(x)$ for $x$ larger than that error.

**Dependence control.** For $i<j$, one uniform observation gives two
nested Bernoulli indicators with correlation
$\rho=\sqrt{q_i(1-q_j)/(q_j(1-q_i))}\le2^{-(j-i)/2}$.
Any square-integrable functions of all indicators at the two cuts have
absolute correlation at most $\rho$. Indeed expand centered functions
in products of standardized indicators over nonempty subsets of the
$n+m$ observations. These are orthonormal bases by independence.
Cross terms vanish unless subsets match, when the factor is
$\rho^{|S|}$. Apply Cauchy–Schwarz. This gives a finite-sample reason
to space corners by log odds, where correlation decays exponentially.

For $B=\sum_i1\{Z_i<x\}$ the covariance bound and twice the geometric
mean bounded by the sum give
$$
 {\rm Var}(B)\le C_0 EB,\qquad C_0=1+2\sum_{k\ge1}2^{-k/2}.
$$
Take $x=A/(s\log s)$ with fixed $A>0$. Then $EB\to A$.
By the second moment inequality $P(B>0)\ge EB/(EB+C_0)$.
For level $2x$ this implies limiting inferior miss probability at
least $A/(A+C_0)$. Choose $A>C_0\alpha/(1-\alpha)$ to prove the
claim. If the level times $s\log s$ diverges, the same argument for
arbitrarily large fixed $A$ forces coverage to zero. The construction
also disproves a uniform claim that many small steps behave like a
smooth curve. One may truncate the sequence at $h^{-1/4}$ and split
the remaining rise into small jumps after a gap, keeping the next
negative cut at least twice the last tested location.

## 5. A computable sufficient bound using local crossing probabilities

Partition each probability axis into intervals. For a negative interval
$B$ compute the law of
$X_B=\inf_{t\in B}P_t(I\ge D(t))$ for an independent uniform empirical
count process $D$. For a positive interval $C$ use
$Y_C=\inf_{r\in C}P_r(J\le E(r))$. For every upper miss in the box,
$X_BY_C<\ell$. These variables are independent across classes.
The lower test uses reversed tails. This is valid for arbitrary ROCs
by coupling all cuts with the same two uniform samples.

For example $X_B\ge x$ on $[a,b]$ iff each negative order statistic
$U_i$ with $U_i\le b$ satisfies
$\max(a,U_i)\ge Q_i(x)$, where $Q_i$ is its Beta quantile.
For $Q_i(x)>a$ impose $U_i\ge\min(b,Q_i(x))$ up to null equalities.
The other tail follows by reflection, using one-sided limits.
Thus the [ELL count recursion](ell_band.md) evaluates each marginal
survival. For a certified bound on the product, bin one variable
and use the lower endpoint in each bin, accounting for endpoint
atoms. For example, a bin $[u,v)$ contributes at most
$P(u\le X_B<v)P(Y_C<\ell/u)$ with the second factor one at zero.
Include any final atom at one.

Assign each box the sum of its two directional bounds. Any completed
monotone ROC visits a chain of boxes under a consistent half-open
partition (include one in the final interval). It extends to a
right/up lattice path. The maximum sum along such paths, obtained by
adding each weight to the larger predecessor total, bounds the
unrestricted error by union. Closed intervals in the probability
calculations enlarge the bound safely. Taking the minimum over
predeclared partitions is valid since each result already bounds the
same supremum. One box recovers the global product argument with
separate directions. Local boxes avoid pairing extrema from corners
that cannot coexist on a monotone path, at the cost of a union bound.
The [rate proof](path_tail_rate.md) uses this local argument with
shrinking cells. The finite-sample constants remain a separate issue.

## 6. The regular interior and the effect of a kink

Suppose $n/m\to\lambda\in(0,\infty)$ and $R$ is continuously
differentiable on a neighborhood of a compact interval $D\subset(0,1)$,
with its values bounded away from zero and one there. Write
$$
 \sigma^2(t)=R'(t)^2t(1-t)+\lambda R(t)(1-R(t)).
$$
Let $\hat R(t)=p_{\lfloor nt\rfloor+1}/m$ on this interval, and
$Z_n=\sqrt n(\hat R-R)$. For bounded $a$ the scores at
$r=R(t)+a/\sqrt n$ satisfy uniformly on $D$
$$
 A_U=\Phi((Z_n(t)-a)/\sigma(t))+o_P(1),\qquad
 A_L=\Phi((a-Z_n(t))/\sigma(t))+o_P(1).
$$
Thus for a fixed level below one half the edges are
$\hat R(t)\pm\Phi^{-1}(1-\ell)\sigma(t)/\sqrt n+o_P(n^{-1/2})$.
The implicit studentization uses both samples even though the formula
never estimates a slope.

**Proof.** In the uniform rank representation, empirical CDF and
quantile process convergence on the interior give
$Z_n\Rightarrow Z=\sqrt\lambda B_1(R)-R'B_0$ for independent standard
bridges, by the same composition expansion as in
[theory §6](fiducial_band_theory.md). In particular the process on a
slightly larger compact interval is stochastically equicontinuous.
The fresh $I/n$ lies within $n^{-1/3}$ of $t$ except with uniformly
vanishing probability. For either index $I$ or $I+1$ this gives
$$
 \sqrt n(p_{I+\{0,1\}}/m-R(t))
 =Z_n(t)+R'(t)(I-nt)/\sqrt n+o_P(1)
$$
where the remainder is small in conditional probability uniformly in
the cut. Indeed on $|I-nt|\le C\sqrt n$ use equicontinuity and the
uniform Taylor remainder, then let $C$ grow. The single index shift
costs $o_P(1)$ on this scale. The fresh centered positive count
$\sqrt n(J/m-r)$ is independent of $I$. Uniform binomial normal
approximation on compact probability ranges and convolution give the
displayed score limits. The positive-count variance is bounded away
from zero, so vanishing perturbations and inclusive ties have vanishing
effect. Monotonicity and tightness of $\sup|Z_n|$ permit inversion
first on bounded $a$ and then on expanding bounds.

In particular the interior minimum score converges to
$\Phi(-\sup_D |Z|/\sigma)$, with the supremum taken over the
pointwise standardized process. For the diagonal this process has
the law of a standardized bridge regardless of class ratio. More
generally, set $v(t)=R'(t)\sqrt{t(1-t)}/\sigma(t)$ and
$w(t)=\sqrt{\lambda R(t)(1-R(t))}/\sigma(t)$. Its covariance is
$$
 v(s)v(t)e^{-|\operatorname{logit}s-\operatorname{logit}t|/2}
 +w(s)w(t)e^{-|\operatorname{logit}R(s)-\operatorname{logit}R(t)|/2}.
$$
This follows by dividing the bridge covariance by its marginal standard
deviations. Rapid changes in the relative weights can decorrelate
nearby columns even if both logit distances are small. Matching the
marginal normal scores therefore does not justify a diagonal simultaneous
cutoff. This compact-interval result does not calibrate the moving tails.

**At a fixed continuous kink** $t$ with finite one-sided slopes
$d_-,d_+$, replace the linear term by the directional map
$g(x)=d_-x$ for negative $x$ and $d_+x$ otherwise. Let $H,H'$ be iid
$N(0,t(1-t))$ and $V,V'$ iid $N(0,\lambda R(t)(1-R(t)))$, all
independent. At the truth the limiting upper score is the random variable
$$
 P\{V'\le V+g(H'-H)\mid H,V\}.
$$
Indeed the empirical negative quantile at the fresh index is displaced
by the fresh count fluctuation minus the observed bridge fluctuation,
before applying the ROC. Uniform one-sided Taylor expansions on bounded
displacements and the same positive-count smoothing prove the formula.
For equal slopes it is uniform. If $d_+>d_-$ then $g(x)\ge d_-x$,
strictly on a half-line. The upper score strictly increases under this
coupling and the complementary lower score decreases. For a downward
slope change the direction reverses. This gives a directional diagnostic
even for continuous ROCs where the staircase product law does not apply.

## 7. Pointwise melding calibration can disconnect the tube

The [literature review, §H.4](literature_references.md) suggests using
the sharp pointwise null CDFs in §2. For a fixed observed path, write
$$
 H_U(t,r)=P_{t,r}\{B_U(D,E;t,r)\le A_U(t,r)\},
$$
and similarly for $H_L$. In this formula only the counts $D,E$ are
random. Both are valid directional p-values since the actual score
dominates its extremal counterpart in the count coupling. The outer
CDF must include ties. This also works at completed-graph points by
generating both observed count processes from independent uniforms.
In fact for any $R(t-)\le r\le R(t)$, the observed count at $r$ lies
between $p_D$ and $p_{D+1}$ almost surely at a fixed $t$, as no
negative pivot equals that fixed cut.

**Counterexample at a conventional level.** Take $n=2,m=6$,
$(p_1,p_2)=(0,5)$ and $t=.05$. The following values are rounded
from integer binomial sums.

| $r$ | $A_U$ | $H_U$ | Both recalibrated tails at least .025? |
|---:|---:|---:|---|
| .95 | .02766628 | .02967870 | yes |
| .96 | .02313801 | .02419253 | no |
| .97 | .01836766 | .02960908 | yes |
| .98 | .01334497 | .01847760 | no |

Here $H_L>.99999$ throughout the four rows. For replication, let
$f_i=P_t(I=i)$, $c_j=P_r(J\le j)$. Then
$A_U=f_0 c_0+f_1 c_5+f_2$. In the sum for $H_U$ the accepted
count pairs satisfying $B_U\le A_U$ have $E\le3,5,6$ respectively
for $D=0,1,2$ in the first two rows, changing to $E\le4,5,6$
in the last two. The extra atom $(0,4)$ explains the reversal.
Monotonicity in $t$ fails too. With $n=2,m=3$, path $(1,1)$
and $r=.75$, increasing $t$ from .14 to .15 drops $H_U$ from
.274375 to .175234375. Direct bisection of the recalibrated score
can therefore silently discard an accepted component.

### Least monotone majorant and an honest staircase band

Use the following envelope of the **p-values**, before inversion:
$$
 H_U^+(t,r)=\sup_{s\le t,\,v\ge r} H_U(s,v),\qquad
 H_L^+(t,r)=\sup_{s\ge t,\,v\le r} H_L(s,v).
$$
It is pointwise valid by domination and has the required monotonicity
in both arguments by set inclusion. Any majorant with those
monotonicities must dominate the indicated supremum. For the function
$g(x)=x(1-\log x)$ with $g(0)=0$, the §2 product bound gives
$$
 A_\bullet\le H_\bullet\le H_\bullet^+\le g(A_\bullet).
$$
For the first inequality, if $E\le p_{D+1}$ then the upper
extremizing path (zero through $D$, then $E$) is below the observed
path, so $B_U\le A_U$. That event has probability $A_U$. Similarly
$E\ge p_D$ puts the other extremizer above the observed path, giving
$B_L\le A_L$ on an event of probability $A_L$. For the last inequality
the product bound also holds with inclusive tails by continuity
of the dominating uniform-product CDF, and $g(A_\bullet)$ is already
monotone in the required directions.

For a declared class of staircases with at most $s\ge1$ jumps before
one (count an initial atom), set $\beta=\alpha/(2s+1)$ and retain both
majorants at least $\beta$. Each true corner has failure probability
at most $\beta$ by pointwise validity, and §2 counts at most $2s+1$.
By monotonicity those checks suffice on the entire completed graph,
even if a majorant is discontinuous. The procedure is therefore honest
on this class. If there is no terminal jump one can use $\alpha/(2s)$.

For an interval implementation take the supremum of the upper-test
acceptance set and infimum of the lower-test acceptance set at each
$t$. Both are nondecreasing (the first set contains zero, the second
contains one). Since $H_\bullet^+\ge A_\bullet$ and
$A_U+A_L\ge1$, both tests pass somewhere at each cut. Taking closed
endpoints can only widen. Pin one at the terminal point after preserving
the left-limit check. The supremum definition is over the continuum.
A finite table of prefix/suffix maxima is exact for a declared finite
lattice, but underestimates the continuum suprema in general. It
cannot inherit this staircase guarantee without bounding the gaps.

**Width comparison at a common error budget.** Writing $B_A$ for the
original tube and $B_+$ for this procedure, the sandwich above implies
$$
 B_A(\beta)\subseteq B_+(\beta)\subseteq B_A(g^{-1}(\beta)).
$$
The left band has no such general staircase guarantee at this level.
The right band pays the worst pointwise cost at every corner. This
comparison uses the same $\beta$ for every check, separately from the
sharper accounting of §2.

**Exact gain on separation.** On the path with all positives first,
$A_U=1$ and $A_L=z+(1-z)r^m$ with $z=(1-t)^n$. For interior $t,r$,
$B_L$ attains its minimum $A_L$ exactly when $D=0$ or $E=m$.
Thus $H_L=A_L$ there, with equality also by direct evaluation on the
boundary. This function already has the right monotonicity, so
$H_L^+=A_L$. The new lower edge is the [sharp separated-path
frontier](frey_band.md) at $\beta$, whereas the comparison raw band
uses $g^{-1}(\beta)$. At $\alpha=.05,s=1$, the initial zero strip
shrinks from approximately $-\log(g^{-1}(.05/3))/n$ to
$\log(60)/n$ for large $n$. The improvement comes from charging the
actual pointwise null law in a region where the uniform product bound
is loose. It does not establish improvement over an optimally calibrated
common cutoff, nor honesty for arbitrary ROCs.

### Certified outer evaluation of the majorant

A finite table can give a safe approximation by bounding whole cells.
For the upper test take a closed cell $C=[a,b]\times[c,d]$ and set
$$
 M_U(C)=P_{b,c}\{ B_U(D,E;a,d)\le A_U(b,c)\}.
$$
The three pairs of arguments are intentional. For fixed counts the
extremal score is the raw score of a fixed path, hence is minimized
at $(a,d)$. The observed score is maximized at $(b,c)$. The resulting
event is increasing in $D$ and decreasing in $E$ because raising $D$
or lowering $E$ lowers the extremizing path. Binomial coupling therefore
maximizes its probability at $(b,c)$. This proves $H_U\le M_U(C)$
throughout the cell. By reversal use
$$
 M_L(C)=P_{a,d}\{ B_L(D,E;b,c)\le A_L(a,d)\}.
$$
These are ordinary sums over count pairs. In the upper sum the
qualifying $E$ values form a prefix for each $D$, with a nondecreasing
last index as $D$ grows. Advance a single pointer and use binomial
CDFs. The lower sum uses suffixes. Thus each cell costs $O(n+m)$
given the marginal tables, including evaluation of both raw scores.

For each query take the maximum over cells meeting its order rectangle
in the majorant definition. On a rectangular mesh use a prefix maximum
in one axis and a suffix maximum in the other, reversing for the other
test. Clip each maximum from above at $g(A_\bullet)$ evaluated at the
query. These are monotone upper bounds on $H_\bullet^+$, so inversion
preserves the guarantee and the width sandwich. At a grid boundary
include every touching cell. In floating point one needs outward
probability enclosures and must include undecided comparisons for a
rigorous certificate.

**Convergence.** Under nested subdivision the bounds decrease. Each
child tightens the event and moves the probability law in the less
favorable direction for inclusion. For fixed query and vanishing mesh
choose maximizing cells and pass to a subsequence approaching a point
of the compact query rectangle. Every count pair included infinitely
often must satisfy the inclusive inequality at the limit by continuity.
The finite sum and continuous binomial masses then give limsup at
most the exact majorant. This proves pointwise convergence including
ties. It does not assert a uniform rate or endpoint convergence on
a flat acceptance boundary.
