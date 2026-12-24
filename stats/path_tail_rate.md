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
The extremizing sequence may change with sample size. For a proposed proof of the limiting
constant on the raw and local scales see [the survival argument](path_tail_constant.md).
The [concavity note](path_tail_concavity.md) treats a restricted
class and gives an exact finite-sample counterexample. Neither
asymptotic calculation supplies a small-sample guarantee. No claim
about necessity for a coarser grid, a fixed smooth ROC, or a
data-dependent cutoff follows.

**Extensions below.** Section 4 closes the imbalance gap: for
$\log N\le h^{1/50}$ the order is
$1/[\log N\,\log\log N\,\log\log h]$. Section 5 motivates the candidate
constant, $\ell^*D(h)\to-\log(1-\alpha)/4$
at equal sizes. Section 6 treats smooth curves. Section 7 shows that
sample sizes below about $10^6$ are in a different, resolution-limited
regime, and reports staircases worse than any found by search.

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
$[a,b]$ on the left and any integer $j\le2L^4$, the probability mass
at $b$ is at most $e^2$ times that at $t\in[a,b]$, since the log-mass
derivative in logit coordinates is $j-kt$. A fresh count at $b$ exceeds
$2L^4$ with probability at most $\exp(-cL^4)$, by binomial
concentration. If a crossing occurs at $t$ then $D_b\ge D_t$, so the
tail at $b$ evaluated at $D_b$ is at most $e^2 u+\exp(-cL^4)$. No
bound on the observed count is needed.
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
The argument uses the gaps only through separation of neighbouring
counts by many standard deviations. Sections 4 and 7 exploit this:
corners need not be $1/b$ apart in log odds to keep their products.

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

## 4. Imbalance: where each logarithm comes from

Call the class of size $N$ long and the other short. Put
$b=\log\log N$ and $a=\log\log h$.

**Theorem 2.** For fixed $0<\alpha<1$, as $h\to\infty$ with
$\log N\le h^{1/50}$,
$$
 \frac{c_\alpha}{\log N\,\log\log N\,\log\log h}
 \le\ell^*_{n,m}(\alpha)\le
 \frac{C_\alpha}{\log N\,\log\log N\,\log\log h}.
$$
If $\log N\le(\log h)^K$ the two iterated logarithms are comparable and
the order is $1/D(N)$. Thus the first theorem's lower bound is the
sharp one under quasi-polynomial imbalance. Beyond that neither
$1/D(N)$ nor $1/D(h)$ is correct. The exponent $1/50$ is what the
coupling below tolerates and is not optimized. For $\log N$ above a
power of $h$ the short class cannot separate enough corners and the
order is open. With $h=1$ the level $\alpha/2$ is honest for every $N$
by §1 of the band notes.

**Reading.** The factor $\log N\log\log N$ counts independent
excursions of the long class: $\log\log N$ per unit of log odds. The
last factor counts the dyadic scales over which a small product can be
split between the classes. It is capped by how extreme the short
class's tail value can become along one path, about $e^{-a}$.

### 4.1 Sufficiency by grouping rows

Let $K$ be the number of boxes a monotone graph can visit and $K_s$
the partition size of the short class in the local lemma, so
$K=O(L\log N+L^5)$ and $K_s=O(L\log h+L^5)$. Group the visited boxes
by their short-class cell $C$. The graph meets $K_C$ consecutive cells
of the long class there, with $\sum_C K_C\le K$. Let $M_C$ be the
minimum of their infima. By the lemma and a union,
$P(M_C<u)\le\min(1,CK_Cu)$ for $u\ge\ell$, and $M_C$ is independent
of $Y_C$. Group $Y_C$ below $K_C\ell$ and in dyadic bins above it,
as in §1, up to $1/K_C$ on the other factor. This gives
$$
 P(M_CY_C<\ell)\le CK_C\ell\,[1+\log^+(1/(K_C\ell))].
$$
Use $x(1-\log x)$ up to $x=1$ and the constant one thereafter,
with $x=K_C\ell$, increasing the overall constant if necessary.
This envelope is concave and nondecreasing. Jensen's inequality
over at most $K_s$ rows, and the two directions, yield
$$
 W_{n,m}(\ell)\le C\ell K\,[1+\log^+(K_s/(K\ell))].
$$
At comparable sizes this is the bound of §1. Take
$\ell=a_0/(b\,a\log N)$ with $a_0$ small. Then $L\le b+3\log b$,
$K\ell\le Ca_0/a$ and the logarithm is at most
$\log K_s+\log(a/a_0)\le C'a+\log(1/a_0)$, using
$\log L\le\log\log\log N+1\le a$ under the size condition. The bound
becomes $Ca_0[C'+\log(1/a_0)/a]$, which is small with $a_0$.

### 4.2 Obstruction along the long axis

Use $s=\lfloor b\log N/2\rfloor+1$ corners. On the long axis their
logits are $-\tfrac12\log N+i/b$. On the short axis they are
$-\tfrac12\log h+i\gamma/b$ with $\gamma=\log h/\log N$. Jump to the
$i$-th height at the $i$-th location and to one at one. The proof of
§2 changes as follows. Write $S_i$ for the short-class coordinate of
the Gaussian pair $G_i$.

*Steps 1 and 2.* Relative gaps on the short axis are $\gamma/b$.
Concentration to a small multiple of that scale fails with probability
at most $s\exp(-c\gamma^2\sqrt h/b^2)\to0$. In the coupling the short
class has $\rho=e^{-\gamma/(2b)}$ and conditional variances at least
$c\gamma\sqrt h/b$. The accumulated error is
$O(s\,e^{10b}(\gamma\sqrt h/b)^{-1/2})$, which vanishes when
$(\log N)^{12}\ll h^{1/4}$.

*Step 3.* Put $a'=\min(a,z/2)$. Let $F_i$ require both coordinates
positive, $S_i^2/2\in[a'/4,a']$ and $\|G_i\|^2/2\in[z,z+1]$.
Given $S_i=y$ the other coordinate must lie in a shell of half-square
$w=z-y^2/2\ge z/2$, with probability of exact order
$e^{-w}/\sqrt w$. Integrating over $y$,
$$
 p=P(F_i)\asymp e^{-z}\sqrt{a'/z},\qquad
 T_i\le Ce^{-z}/\sqrt{za'}\ \text{on}\ F_i .
$$
Hence a level $\ell=C'e^{-z}/\sqrt{za'}$ has $p\asymp\ell a'$. At
equal sizes $a'=z/2$ and this is the sector event of §2. Choose $z$
with $sp=A$, so that $\ell\asymp A/(s\,a')\asymp A/(b\,a\log N)$.

*Step 4.* Let $r,r'$ be the lag correlations of the long and short
coordinates, so $r\le r'$.

- **Radial deficit.** Given $G_i\in F_i$, the conditional mean of
  $G_j$ has squared length at most $2z+2-(1-r^2)z$, since the long
  coordinate of $G_i$ has square at least $z$. Its conditional
  covariance is at most $(1-r^2)$ times the identity. Reaching radius
  $\sqrt{2z}$ needs a displacement of at least
  $[(1-r^2)z-2]/(2\sqrt{2z})$. Hence
  $P(F_iF_j)\le p\exp(-(1-r^2)z/64)$ when $(1-r^2)z\ge4$. Lags below
  $b$ sum to $Cp$. The $O(b\log z)$ lags with $r>z^{-2}$ beyond them
  add $o(p)$. This holds for every $r'\ge r$ and can replace the first
  two cases of §2.
- **Both far**, $r\le z^{-2}$ and $r'\le a'^{-2}$. The density ratio
  bound of §2 on each coordinate gives $(1+o(1))p^2$.
- **Long far, short near.** Bound the long pair by its density ratio
  and apply Cauchy–Schwarz to the short pair. With $\pi(y)$ the
  conditional probability above,
  $E[\pi(S)^2;S^2/2\le a']\le Ce^{-2z}e^{a'}/(z\sqrt{a'})$, which is
  $Cp^2e^{a'}a'^{-3/2}$. There are at most $8sb\log a'/\gamma$ such
  ordered pairs. Their total is
  $(sp)^2\,O(\log a'\,e^{a'}a'^{-3/2}/\log h)=o((sp)^2)$ because
  $e^{a'}\le\log h$.

Thus $EB^2\le C\,EB+(1+o(1))(EB)^2$ and the conclusion of §2 follows
with the new level. The last case is the reason for truncating the
short coordinate. Without it the count $B$ clumps on a few large
values of the short class's tail and the second moment diverges.

## 5. The Gaussian limit and the flux heuristic

The [survival proof](path_tail_constant.md) gives a different route to
the leading worst-case constant. It also shows why a single Poisson
approximation cannot apply to every path. The calculation here is
motivation and a numerical comparison.

**Limit object.** In the Gaussian range the standardized count
processes of the two classes converge, in log-odds time
$\tau_1=\operatorname{logit}t$ and $\tau_2=\operatorname{logit}r$, to
independent stationary Ornstein–Uhlenbeck processes $X,Y$ with
correlation $e^{-|\text{lag}|/2}$. Step 1 of §2 keeps the product
at any corner whose neighbours are several count standard deviations
away. Staircases can therefore be far finer than the $1/b$ spacing of
§2. The worst case is governed by a continuum functional along a
monotone path $\lambda\mapsto(\tau_1,\tau_2)$:
$$
 \inf_\lambda\bar\Phi(X(\tau_1(\lambda)))\,\bar\Phi(Y(\tau_2(\lambda))).
$$

**Flux heuristic.** Each process solves $dX=-\tfrac12X\,d\tau+dW$.
Consider the drift flux as a candidate high-level rate for clusters
of excursions. Brownian paths can recross immediately, so a literal
count of all boundary crossings is inappropriate.
Let $h_\Phi=\varphi/\bar\Phi$ be the normal hazard and
$z_\ell=\Phi^{-1}(1-\ell)$. On the boundary
$\bar\Phi(x)\bar\Phi(y)=\ell$ the normal is proportional to
$(h_\Phi(x),h_\Phi(y))$ and
$\varphi(x)\varphi(y)/h_\Phi(y)=\ell h_\Phi(x)$. Parametrizing by
$x$ and then by $y$ for the two drift components,
$$
 \text{rate}=\frac{\ell}{2}\,\Psi(z_\ell)\,(\dot\tau_1+\dot\tau_2),
 \qquad
 \Psi(u)=\int_{-\infty}^{u}x\,h_\Phi(x)^2\,dx=\frac{u^4}{4}+u^2+O(\log u).
$$
For one process the same calculation gives $z\varphi(z)/2$ per unit
time. That is the Pickands constant behind the Darling–Erdős and
[Jaeschke (1979)](https://doi.org/10.1214/aos/1176344558) limits, and
it gives the one-sample equal-local-level cutoff
$-\log(1-\alpha)/(4\log n\log\log n)$ per side.

**Interpretation.**

1. The flux depends only on the two clock lengths. The actual
   probability of any hit can depend strongly on the schedule.
   [The broken-line example](path_tail_constant.md) travels both
   full lengths with negligible limiting risk at the critical scale.
2. For proportional clocks under polynomial imbalance the candidate
   two-direction exponent is $2\ell\Psi(z_\ell)\log(nm)$.
   Since $\Psi(z_\ell)\sim L^2$, the survival argument recovers
   this leading term and bounds all other schedules. It does not
   establish the lower-order terms in the flux formula.
3. At equal sizes the unrestricted raw cutoff is smaller than
   the diagonal cutoff by a factor asymptotic to $\log\log h$.
   See [diagonal calibration](path_tail_concavity.md) for why a
   population concavity restriction changes the leading order.

**Check.** [`rate_checks.py flux`](experiments/path_tail_20261223/rate_checks.py)
simulates both processes for time 12 each on a mesh of $2.5\times10^{-4}$
(6,000 pairs). The formula includes the probability $g(\ell)$ of starting
inside the set.

| $z_\ell$ | Product, simulated | Product, formula | One process, simulated | One process, formula |
|---:|---:|---:|---:|---:|
| 3.0 | .310 | .364 | .070 | .078 |
| 3.4 | .135 | .161 | .027 | .025 |
| 3.8 | .049 | .055 | .007 | .007 |
| 4.2 | .015 | .015 | .002 | .002 |

Agreement improves with the level, as a first-order rate should.

## 6. Smooth curves in the same limit

On a fixed regular interior the limiting score is a normal tail of the
unit-variance mixture $vX+wY$ of §6 of the band notes. With locally Lipschitz weights its local
correlation is $1-\tfrac12(v^2d\tau_1+w^2d\tau_2)$. The
one-process flux suggests a leading exponent per direction of
$\tfrac12z\varphi(z)\,I(R)$ with
$$
 I(R)=\int v^2\,d\tau_1+w^2\,d\tau_2 .
$$
This is a variance-weighted mean of the two log-odds speeds. For the
diagonal at equal sizes $I=2\log h$.

- **Resolved corners versus a regular projection.** It collects the sum
  of the two speeds where a smooth curve collects their weighted
  mean, and its product boundary carries $\Psi(z)$ in place of
  $z^2/2$.
- **Early climbers are easier.** A curve that rises while $t$ is
  still extreme has its variance on the positive class while the
  negative log odds do most of the travelling. The weight then sits
  on the slow coordinate and $I$ falls. This matches the lower
  critical scores at high AUC, 2.31 against 2.58 for binormal .99
  and the diagonal at 300 per class.
- **Effective length.** The [potential argument](path_tail_constant.md)
  proves the sharp diagonal bound on a common logit window. This alone
  cannot order suprema. The [concavity argument](path_tail_concavity.md)
  controls changes in the projection angle and shows where the
  finite-sample version fails. Unrestricted smooth sequences can still
  approximate the worst staircases.

**These asymptotics are far away.** The score averages the path over
the fresh count's window, of log-odds width $1/\sigma_t$ with
$\sigma_t^2=nt(1-t)$. Excursions have width about $1/z^2$. The limit
above needs $\sigma_t\gg z^2$, so $nt(1-t)$ in the thousands. At 300
per class the formula predicts a diagonal score of 3.38 against the
observed 2.58. At practical sizes smooth curves are easy mainly
because of this averaging. A separated corner switches it off, since
there the score is an exact product of tails at one location.

## 7. Practical sizes are resolution-limited

**Mechanism.** At a staircase corner
$A_U=\sum_kP(D_k\le I<D_{k+1})\,P(J\le E_k)$ exactly. The term from
the corner below is at most $P(J\le E_{i-1})$, about
$\bar\Phi(y+c)$ when corners are $c$ count standard deviations apart
and the positive class stands at normal score $y$. It is negligible
beside $\bar\Phi(x)\bar\Phi(y)$ once $c$ is about 4 at the levels of
interest. A staircase therefore holds about $\pi\sqrt h/c$ product
corners, the length of the axis in the variance-stabilized coordinate
$2\arcsin\sqrt t$. The limit of §5 needs enough of them to fill every
excursion width, of order $L\log h$ corners. The two counts meet
around $h=10^6$, to an order of magnitude. Below that the number of
separable corners, not the excursion density, sets the worst case.

**Experiment.** [`rate_checks.py stairs`](experiments/path_tail_20261223/rate_checks.py)
evaluates diagonal staircases with $K$ corners equally spaced in
$2\arcsin\sqrt t$, with no search. Critical normal scores at
$\alpha=.05$ ([output](experiments/path_tail_20261223/rate_checks.txt);
standard errors about .02 to .03):

| Classes | Diagonal | Random-walk search | Spaced corners, best $K$ | $K/\sqrt h$ | Product envelope |
|---|---:|---:|---:|---:|---:|
| 15/15 | 1.63 | 2.41 | 2.41 at 3 | .77 | |
| 50/50 | 2.09 | 2.82 | 2.84 at 5 | .71 | 3.50 |
| 150/150 | 2.44 | 3.01 | 3.08 at 9 | .73 | |
| 300/300 | 2.58 | 3.18 | 3.25 at 13 | .75 | 3.72 |
| 1,000/1,000 | 2.71 | 3.26 | 3.40 at 22 | .70 | 3.83 |
| 270/30 | 2.29 | 2.84 | 2.85 at 5 | .91 | |

The search column is the fresh-sample score in
`worst_staircases.jsonl`. The last column is the critical score of
$\inf_tP_t(I\ge D_t)P_t(J\le E_t)$ and its reflection along the
diagonal (`rate_checks.py floor`).

**Reading.**

- **A one-parameter family matches or beats the search at every
  size.** The margin grows with $h$, to .14 at 1,000 per class. The
  best corner count is $.70$ to $.77\sqrt h$ at equal sizes, a spacing
  of four to five standard deviations. The optimum is flat. Spacings
  between arcsine and logit gave scores within .05 of these. Use
  this family to seed any further search and the level table.
- **The worst case is still rising faster than the limit suggests.**
  A Bonferroni count $2Kg(\ell)$ over the corners overstates the risk
  by a factor 2.5 to 3. Equivalently $\alpha/(\sqrt hg(\ell^*))$ lies
  between .45 and .6 from 50 to 1,000 per class. If that persists the
  score reaches about 3.6 at 3,000 and 3.75 at 10,000 per class, on
  its way to the limit formula's 4.2 to 4.3 near $10^6$. This is an
  extrapolation from four sizes.
- **Product envelopes cannot close the gap.** Any certificate that
  bounds the score by a product of classwise tail values at the same
  point must protect the last column. That is .4 to .65 above the
  worst staircase found. The box certificate of the band notes §5
  cannot do better at any mesh. A sharper certificate has to use the
  averaging of §6, which the product discards.
- **A candidate envelope that keeps the averaging.** For any two true
  points, $A_U(t,r)\ge P_t(I\ge D_{t'})\,P_r(J\le E_{r'})$, because
  $I\ge D_{t'}$ puts the next negative beyond $t'$. Maximizing over
  the witness $(t',r')$ lets a smooth stretch trade one factor
  against the other. At well-separated corners the
  witness at the corner itself is asymptotically sufficient under
  the count separation conditions of §2. At finite separation the
  maximizing witness can move.
