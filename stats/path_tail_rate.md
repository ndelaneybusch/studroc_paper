# The worst-case common cutoff for path-tail ROC bands

[Band definition and notation](path_tail_band.md) · [Quantile melding and prior work](literature_references.md)

## Result

Let $W_{n,m}(\ell)$ be the supremum over continuous score laws of the
probability that either original path-tail score falls **strictly below**
$\ell$ anywhere on the true ROC. Let $\ell^*_{n,m}(\alpha)$ be the
supremum of common deterministic cutoffs in $(0,1/2]$ with
$W_{n,m}(\ell)\le\alpha$. Put $h=\min(n,m)$, $N=\max(n,m)$ and
$D(k)=\log k\,(\log\log k)^2$ for large $k$.

**Theorem.** For fixed $0<\alpha<1$ as $h\to\infty$,
$$
 \frac{c_\alpha}{D(N)}\le\ell^*_{n,m}(\alpha)
 \le\frac{C_\alpha}{D(h)} .
$$
In particular if $\log N=O(\log h)$, including polynomial imbalance,
the order is **$1/[\log h\,(\log\log h)^2]$**. Levels with
$\ell D(h)\to\infty$ have worst-case coverage tending to zero.
Those with $\ell D(N)\to0$ have worst-case coverage tending to one.

This concerns the unsampled continuum band and the unrestricted class.
The extremizing sequence may change with sample size. The theorem gives
neither a limiting constant nor a table for small samples. It leaves a
gap for super-polynomial imbalance. No claim about necessity for a
coarser grid, a fixed smooth ROC, or a data-dependent cutoff follows.

**Where the extra logarithm comes from.** The pointwise melding failure
has size $\ell\log(1/\ell)$ at a well-separated corner. There are order
$\log h$ units of useful log-odds range. At the extreme levels of
interest, distinct excursions can occur on intervals of log-odds
length $1/\log\log h$. The fixed-spacing construction of §4 of the
band notes misses this last factor. The proof below controls the
dependence at the finer spacing. In contrast the [one-sample exact
Berk–Jones law, Theorem 4.1](https://arxiv.org/pdf/1311.3190) has only
one factor of $\log\log h$ in the denominator.

## 1. A uniform bound for every monotone path

Write $L=\log(1/\ell)$, initially large. For a sample of $k$ iid uniforms
let $D_t$ be the count up to $t$ and
$P_t(d)=P\{\operatorname{Bin}(k,t)\ge d\}$. At each fixed $t$,
$P_t(D_t)$ is super-uniform. The reflected count gives the other tail.
We need a version local in $t$ and uniform down to $\ell$.

**Local lemma.** For $k>4L^4$ there is a deterministic partition into
$O(L\log k+L^5)$ intervals such that on each interval $B$,
$$
 P\{\inf_{t\in B} P_t(D_t)<u\}\le C u,\qquad \ell\le u\le1 .
$$
The same partition works for the lower tail and one-sided limits.
Constants in this note are absolute unless subscripted.

*End intervals.* Split at $\ell/k,L^4/k$ and their reflections.
On $[0,\ell/k]$ any upper crossing below one requires an observation,
with probability at most $\ell$. On $[1-\ell/k,1]$ the tail is at least
$(1-\ell/k)^k\ge1-\ell$. Between each pair of nearby splits take
logit mesh at most $L^{-4}$, costing $O(L^5)$ intervals. For a cell
$[a,b]$ on the left, except with probability $\exp(-cL^4)$ the count
at $b$ is at most $2L^4$, by binomial concentration. For any integer
$j\le2L^4$ the probability mass at $b$ is at most $e^2$ times that at
$t\in[a,b]$, since the log-mass derivative in logit coordinates is
$j-kt$. Thus if a crossing occurs, the tail at $b$ evaluated at $D_b$
is at most $e^2 u+\exp(-cL^4)$, by truncating the fresh count too.
On the right $j-kt\le k(1-t)\le L^4$ for every $j$ and no truncation
is needed. Super-uniformity at $b$ proves the bound. Choose reflected
meshes so that reversing one-sided limits gives the other direction.

*Central intervals.* Use logit mesh at most $1/L$, costing
$O(L\log k)$ cells. Here $\sigma_t^2=kt(1-t)\ge L^4/2$.
For $Z_t=(D_t-kt)/\sigma_t$, uniformly for $0\le z\le 4\sqrt L$,
$$
 c_0\bar\Phi(z)\le P(Z_t\ge z)\le C_0\bar\Phi(z).
$$
For detail, Stirling's bounds applied to the binomial mass at
$j=kt+y\sigma_t$ give
$\log[\sigma_t P(D_t=j)/\varphi(y)]=O((1+|y|^3)/\sigma_t)$
for $|y|\le 6\sqrt L$. Indeed both expected counts are at least
$\sigma_t^2$, so the relative perturbations are $O(|y|/\sigma_t)$.
The quadratic term of the binomial relative entropy is $y^2/2$
after multiplying by $k$, and the cubic remainder is bounded by
$C|y|^3/\sigma_t$. Sum the comparable normal masses with lattice mesh
$1/\sigma_t$, much smaller than $1/(1+z)$. The omitted upper tail
beyond $6\sqrt L$ is at most $\exp(-(18-o(1))L)$ by the binomial
Chernoff bound with the same expansion. This proves the comparison
including rounding.

For $u<c_0/2$ set $c_0\bar\Phi(z)=u$ (reduce $c_0$ to at most one).
Then $0<z<2\sqrt L$ for large $L$, and a crossing requires $Z_t>z$.
For larger $u$ increase the lemma constant. At the first such excursion
in $[a,b]$, say at $t$, conditional on the revealed sample up to $t$,
the remaining points are uniform above $t$. One can stop at $a$ or
at an order statistic, since $Z_t$ decreases between arrivals. The
conditional law at an arrival follows by conditioning on its rank,
location and preceding points. With
$\rho=\sqrt{t(1-b)/(b(1-t))}$,
$$
 E(Z_b\mid\mathcal F_t)=\rho Z_t,\qquad
 {\rm Var}(Z_b\mid\mathcal F_t)\le1-\rho^2\le1/L .
$$
Indeed the additional count is binomial with size $k-D_t\le k(1-t)$
and probability $(b-t)/(1-t)$. Since $\rho\ge e^{-1/(2L)}$, with
conditional probability at least $3/4$ we have
$Z_b\ge z-3/\sqrt L$. The normal comparison and the bounded ratio
$\bar\Phi(z-3/\sqrt L)/\bar\Phi(z)$ for this range of $z$ bound the
crossing probability by $C u$ (use the trivial bound for a negative
threshold). This proves the lemma.

*From a cell to a band.* For any actual ROC use independent uniform
count processes on both axes, generating positive placements by inverse
CDF. At a true point the upper score dominates the product of the
negative upper and positive lower binomial tails by §2 of the band
notes. The lower score has the reversed product. In a box the two
axis infima $X,Y$ are independent. The lemma gives
$P(XY<\ell)\le C\ell(1+L)$ by grouping $X$ below $\ell$ and in
dyadic bins $[2^j\ell,2^{j+1}\ell)$ up to one. Each bin costs at
most $C\ell$ by independence, including the last bin with any atom
at one. The monotone graph visits at most the sum of the two partition
sizes in a half-open convention. Its boxes are fixed by the population,
so there is no multiplicity charge for searching over different graphs.
Union over boxes and directions yields
$$
 W_{n,m}(\ell)\le C\ell (L^2\log N+L^6),\qquad h>4L^4 .
$$
Taking $\ell=a/D(N)$ for fixed small $a$ proves sufficiency when
$h>4L^4$. If this condition fails, proof of the stated general bound
requires the small-class modification below.

**Small-class modification.** If $k\le4L^4$, partition the entire
interval between $\ell/k$ and $1-\ell/k$ at logit spacing $1/k$.
The derivative bound $j-kt\le k$ gives the same endpoint argument
without truncation. The cell count is $O(k(L+\log k))=O(L^5)$.
Thus the displayed risk bound holds without the size condition.
At fixed $a$ its limsup is at most $Ca$. Letting $a$ decrease to zero
and using monotonicity proves the vanishing-error assertion.

## 2. Matching obstruction from a denser staircase

Set $H=\log h$, $b=\log H$. Choose $s=\lfloor Hb/2\rfloor+1$ cuts
$$
 q_i=\operatorname{logit}^{-1}(-H/2+i/b),\qquad 0\le i<s .
$$
Jump to $q_i$ at $q_i$, stay flat between jumps, and jump to one at
one. These are attainable using continuous score laws on alternating
blocks. Write $D_i,E_i$ for the observed negative and positive counts
at the jump tops. They are independent uniform count processes of
sizes $n,m$ evaluated at $q_i$. Put
$$
 T_i=P_{q_i}(I\ge D_i)P_{q_i}(J\le E_i)
$$
for independent fresh binomials of the respective sizes.

**Step 1. The path score tracks the product.** Simultaneously except
on an event of probability $o(1)$,
$$
 T_i\le A_U(q_i,q_i)\le T_i+C\exp(-c\sqrt h/b^2).
$$
Indeed successive probability gaps are at least a fixed multiple
of $q_i/b$ on this half-axis. With probability $1-o(1)$ all observed
counts differ from their means by at most a sufficiently small fixed
multiple of their means divided by $b$, by multiplicative Chernoff
and $h q_0\gtrsim\sqrt h$. The same bound applies to fresh counts
per cut with the indicated exponential error. Then $I$ lies strictly
between the preceding and following observed negative counts (use
zero and $n$ at the ends). If $I\ge D_i$ the next negative has exactly
$E_i$ positives above it. Otherwise its count is below the fresh $J$.
This proves the claim without assuming independence across cuts.

**Step 2. Couple the counts to a stationary Gaussian sequence.** Define
$$
 X_i=(D_i-nq_i)/\sqrt{nq_i(1-q_i)},\qquad
 Y_i=(mq_i-E_i)/\sqrt{mq_i(1-q_i)} .
$$
On a common space with probability $1-o(1)$,
$$
 \max_i\|(X_i,Y_i)-G_i\|=o(1/\sqrt b),
$$
where the two coordinates of $G_i$ are independent standard Gaussian
sequences with correlation $e^{-|i-j|/(2b)}$.

Here are details to keep the increasing number of cuts explicit.
For a class of size $k$ use the binomial transition from the previous
cut $p$ to $q$, conditional on previous count $d$. Its increment has
size $k-d$ and success probability $(q-p)/(1-p)$. Given the past,
the standardized count at $q$ is the previous standardized count
times $\rho=e^{-1/(2b)}$ plus a centered unit-variance binomial
innovation times
$$
 \sqrt{1-\rho^2}\sqrt{(k-d)/(k(1-p))}.
$$
Use an independent standard normal innovation $Z$ at each step,
taking the binomial inverse CDF at $\Phi(Z)$, and the same $Z$
in the Gaussian recursion with the last square root omitted.
Initialize by coupling the first binomial directly. Negate both
processes in the positive class.

With probability tending to one all standardized counts and all
normal innovations have magnitude at most $4\sqrt b$, by binomial
and normal concentration and $s=O(e^b b)$. Within those count bounds
the last square root differs from one by $O(\sqrt{b/h})$, and each
conditional binomial variance is at least $c\sqrt h/b$.
The binomial Berry–Esseen bound is $O(\sqrt b\,h^{-1/4})$ in CDF
distance (the sum of third absolute moments divided by the cubed
standard deviation is at most the inverse standard deviation).
On $[-4\sqrt b-1,4\sqrt b+1]$ the normal density is at least
$e^{-10b}$ for large $b$. Consequently the coupled standardized
innovations differ by at most $h^{-1/8}$ there, by bracketing the
inverse with normal arguments $Z\pm h^{-1/8}$. The sum of all step
errors is $O(s(h^{-1/8}+\!b/\sqrt h))=o(1/\sqrt b)$.
This explicit coupling avoids a fixed-dimensional limit at a moving
tail probability.

**Step 3. Count high excursions in a sector.** Fix a constant $A>0$
and set $z=\log(s/A)\sim b$. Let $F_i$ be the event that $G_i$ has
polar angle between $\pi/6$ and $\pi/3$ and squared radius divided
by two in $[z,z+1]$. Its probability is
$p=c_* e^{-z}$ with $c_*=(1-e^{-1})/12$. On $F_i$ both coordinates
are of order $\sqrt z$ and positive. On the coupling event the sum
of squares of the count coordinates divided by two is at least
$z-o(1)$. Applying the binomial normal approximation to each
unconditional fresh tail (a lattice atom costs $O(h^{-1/4})$)
and $\bar\Phi(x)\le\varphi(x)/x$ gives
$$
 T_i\le C e^{-z}/z .
$$
The normal approximation errors are negligible even relative to
$e^{-z}/z$. A sector of fixed angular width retains a constant
fraction of high radii while both normal tail prefactors contribute.
This is where the product structure matters.

**Step 4. Control clustering.** For a pair at lag $j$ let
$r=e^{-j/(2b)}$. The sum of squared radii divided by two has law
$(1+r)U+(1-r)V$ with $U,V$ independent rate-one exponentials,
by orthogonal diagonalization. Joint occurrence requires this sum
to be at least $2z$.

- For $r\ge1/2$, integrating the exponential tails bounds the pair
  probability by $(1+r)e^{-2z/(1+r)}/(2r)\le C p e^{-c j}$,
  since $z(1-r)\gtrsim j$ in this range.
- For $z^{-2}<r<1/2$, domination by $1.5(U+V)$ gives
  $(1+4z/3)e^{-4z/3}$. There are $O(b\log z)$ such lags, so their
  sum is $o(p)$.
- For $r\le z^{-2}$ the joint density at vectors $x,y$ divided by
  the independent density is
  $$(1-r^2)^{-1}\exp\!\left(
  \frac{2r x^\top y-r^2(\|x\|^2+\|y\|^2)}{2(1-r^2)}\right).$$
  On the two annuli this is at most $1+O(1/z)$, so the joint
  probability is at most $(1+o(1))p^2$ uniformly.

Thus $B=\sum_i1_{F_i}$ satisfies $EB=c_*A$ and
$EB^2\le C EB+(1+o(1))(EB)^2$, with $C$ independent of fixed $A$.
Cauchy–Schwarz gives
$$
 \liminf P(B>0)\ge\frac{c_* A}{C+c_* A}.
$$
By Steps 1–3, one such event forces a strict upper miss at level
$C' A/(H b^2)$ for a sufficiently large absolute $C'$, outside an
event of probability $o(1)$. Choose fixed $A$ making the last lower
bound greater than $\alpha$. This proves necessity. Taking arbitrarily
large fixed $A$ proves the claim for diverging multiples by monotonicity.
The same obstruction applies to the supremum over smooth strictly
increasing ROCs without uniform derivative bounds by the fixed-size
approximation in §3 of the band notes.

## 3. What this changes for calibration

The product envelope is sufficient to recover the correct order, even
though optimizing constants by protecting both full marginal processes
separately can be wasteful. The profitable scale for a local-box proof
is a logit width comparable to $1/\log(1/\ell)$ in the bulk. The
polynomial-in-$L$ end meshes above make the proof uniform, but are
too expensive to recommend for actual tables. The [finite-sample
probe](experiments/path_tail_20261223/certified_level.py) uses crossing
probabilities and an entry bound in place of these asymptotic constants.

For an interpretation on the normal scale let $b=\log\log h$ and
assume comparable log sample sizes. Normal tail inversion gives
$$
 [\Phi^{-1}(1-\ell^*)]^2=2b+3\log b+O_\alpha(1).
$$
At the one-sample Berk–Jones scale the corresponding expression is
$2b+\log b+O_\alpha(1)$. Their critical normal scores therefore differ
by only $(\log b+O_\alpha(1))/\sqrt{2b}$, tending to zero. Similar
normal scores can conceal a diverging ratio of admissible tail
probabilities. This comparison concerns asymptotic scales, not a
substitution rule for a particular diagonal calibration.
