# Diagonal calibration under concavity

This is a proposed proof for the [concavity question in the roadmap](next_method_ideas.md).
It builds on [the unrestricted constant argument](path_tail_constant.md).
The restriction is on the **population** ROC. Taking a concave hull of
observations does not impose that restriction on the population.

## Statement

Let $h=\min(n,m)\to\infty$ under polynomial imbalance as in the
constant note. Here use the **shorter** clock $T=2\log h$, $b=\log T$ and
$\ell=c/(Tb)$ for fixed $c>0$. With the same violation convention as
in the constant note, restrict the supremum to nondecreasing concave
ROCs (possibly varying with $n$). Then
$$
 W^{\rm conc}_A(\ell),\quad W^{\rm conc}_H(g(\ell)),\quad
 W^{\rm conc}_{H^+}(g(\ell))\ \longrightarrow\ 1-e^{-2c}.
$$
Each limit is attained by the diagonal. Thus its calibration is
asymptotically least favourable in this class. On the raw scale the
optimal cutoff is asymptotic to $-\log(1-\alpha)/(2Tb)$, on the
local scale to $-\log(1-\alpha)/(2T)$. Both improve by a factor asymptotic to
$b\log(nm)/(2\log h)$ over unrestricted calibration. These are first-order limits.
They do not assert finite-sample validity of a simulated diagonal
cutoff, or accuracy for the nonconcave families in the experiments.

**Mechanism.** On most of the graph the path-tail score measures a
single projected Gaussian fluctuation. Its available excursion length
is at most that of the diagonal. At sharp bends a product of two tails
could be dangerous. Concavity forces such bends either to use up a
limited range of slopes or to cluster along one probability axis.
The second effect matters. Counting each bend separately does not
yield the result.

## 1. Window, clocks and two technical bounds

Write $x=\operatorname{logit}t$, $y=\operatorname{logit}R(t)$,
$V(x)=t(1-t)$ and similarly for $y$. Parametrize the interior
graph by $a=x+y$. Both clocks are nondecreasing and 1-Lipschitz
in $a$. Restrict first to the rectangle where each binomial variance
is at least $2b^{100}$. Its shorter side has length $T-O(\log b)$.
The longer is $O(T)$.
Allow the larger rectangle with variance at least $b^{100}$ for local
comparisons. On compact interior intervals a finite concave function
is absolutely continuous with nonincreasing one-sided slopes.
A possible initial vertical segment and final unit plateau are
outside the rectangle.

**The removed strips cost $o(1)$ uniformly.** Use the thin-strip
argument in §5 of the constant note with $2b^{100}$ in place of
$b^4$ and outermost probability length $1/(Tk)$ on the axis of size $k$. The logit mesh
$b^{-100}$ costs $O(b^{101})$ cells. Truncating the rare count at
$8b^{100}$ bounds likelihood ratios within a cell by a constant,
up to exponentially small discarded mass. A violation of either
raw or local tests implies $A\le C/T$. Comparing to a deterministic
graph point worst in the other coordinate costs at most a constant
factor and $O(1/T)$ additive error. The union costs
$O(b^{101}g(C'/T))=o(1)$.

**OU coupling on the larger rectangle.** For the signed standardized
counts $(X_n,Y_m)$ (negative count minus mean, positive mean minus
count) couple to independent stationary OU processes $(X(x),Y(y))$
of correlation $e^{-|u|/2}$ so that the uniform error is
$o_P(1/\sqrt b)$. Here are the modifications to the coupling in
[§4.1](path_tail_constant.md). Use the same mesh and proof where
variance exceeds $T^{100}$. On each remaining wing of length $O(b)$
use logit steps comparable to $b^{-4}$. Start from probability one
half and run the two halves outwards, using reflected counts to
the left. Given the midpoint count the halves are independent
uniform samples in their halves. The Gaussian halves similarly use
independent innovations given their common midpoint. At the change
of mesh use the current value, keeping the propagated initial error.

On the wings there are $O(b^5)$ steps. The driving normals have
absolute values at most $4\sqrt{\log b}$ with probability tending
to one. The counts in standard units are bounded by $4\sqrt b$
at all grid points with probability tending to one. Conditional
increment variances are at least order $b^{96}$, and the conditional
scale correction is $1+O(\sqrt b/b^{50})$. Thus the innovation
CDF error is $O(b^{-48})$, and inverse coupling costs at most
$b^{-30}$ on the displayed normal range. For the oscillations the
fourth-moment bound per cell is $O(b^{-8})$. A union over $O(b^5)$
cells at threshold $b^{-3/5}$ costs $O(b^{-3/5})$. This proves the
claim. The normal count approximation on the wings must be **relative**
in the tails. The Stirling expansion in [rate notes §1](path_tail_rate.md)
gives relative $1+o(1)$ mass accuracy compared to a normal density
times the lattice step throughout $|z|\le 10\sqrt b$, since
$b^{3/2}/b^{50}\to0$.

We use a high-probability event on which both OU coordinates are
bounded by $5\sqrt b$ and oscillate by at most $1/b$ over intervals
of length $10b^{-8}$. Indeed over $O(Tb^8)$ such intervals use
normal tails at the endpoints and the exponential maximal bound for
the rescaled Brownian increments of the OU process (variance
$O(b^{-8})$). The count coupling then also controls local count
oscillations at the $o(1/\sqrt b)$ scale. All these estimates
depend on the class sizes, not the ROC.

## 2. Sharp bends occupy few effective cells

Use the angle $\theta$ of the standardized tangent, so
$$
 \tan\theta=R'(t)\sqrt{m V(x)/(n V(y))},\quad
 v=\sin\theta,\quad w=\cos\theta,\qquad 0\le\theta\le\pi/2.
$$
Include both one-sided values at kinks. The angle has total variation
$O(T)$. In fact $\log(mR'/n)$ is nonincreasing, while
$q=\tfrac12\log(n V(x)/(m V(y)))$ has variation $O(T)$. The positive
variation of $\arctan\exp(\log(mR'/n)+q)$ is at most half the variation
of $q$ because the outer derivative is at most $1/2$.
Bounded range controls the negative variation as well. Infinite log
slopes are interpreted by limits.

Set $\delta=b^{-4/5}$. Divide the inner arc into intervals of
$a$-length $1/b$, with possibly a shorter last one. Mark a cell
if the range of angles in the cell enlarged by $1/b$ at each end
exceeds $\delta$, using the larger rectangle. The enlarged cells have
bounded overlap. There are $O(T/\delta)$ marked cells. Each lies in
an axis box of logit sides at most $1/b$. By the local crossing lemma
in [rate notes §1](path_tail_rate.md), the probability of a raw miss
within any one such cell is at most $C\ell(1+\log(1/\ell))=O(1/T)$.
Using a fixed multiple of the lemma mesh requires only a bounded
number of subcells.

**Near equal variances.** Put $D=T/b^6$. In marked cells meeting
$|q|\le D$, the change of $q$ is $O(1/b)=o(\delta)$ within the
enlargement. Clip $\log(mR'/n)$ to $[-2D,2D]$ there. This changes the
angle by $O(e^{-D+1})$. A marked cell therefore requires a drop
of at least order $\delta$ in that clipped nonincreasing function.
There are at most $O(D/\delta)$ such cells, giving $o(1)$ total risk.

**Far from equal variances.** A marked cell has a witness in its
enlargement where the right slope gives $\tan\theta\le C/\delta$
and the left slope gives $\tan\theta\ge c_0\delta$ for an absolute
$c_0>0$. Indeed the range exceeds $\delta$ and upward changes
are only $O(1/b)$. Choose an intermediate angle away from both
endpoints and use a downward crossing, including a jump across it.
Group witnesses by sign of $q$ and by arc blocks of length $D/4$.

For $q<-D+O(1/b)$ at the first witness in a block, all subsequent
points through that block satisfy, almost everywhere,
$$
 \frac{dy}{dx}=(m/n)R'(t)e^{2q}
 \le (C/\delta)\exp(2q-q_{\rm first})
 \le (C/\delta)e^{-D/2}.
$$
Here the slope can only decrease and $q$ changes by at most $D/8$.
Thus all those marked cells lie within $O(1/b)$ on the $y$ axis,
including their extensions from the witnesses. For positive $q$
use the last witness and the reverse bound on $dx/dy$ going
backwards, from the lower bound on its left slope. This leaves
$O(T/D)=O(b^6)$ groups, each sharing one short interval on an axis.

For a group of $j$ marked cells, the classwise product bound and
conditioning on the common short-axis infimum give a risk at most
$C j\ell[1+\log(1/(j\ell))]$ in the range $j\ell<1$. This is the
row argument of [rate notes §4.1](path_tail_rate.md). The other
$j$ intervals need not be consecutive. Since
$\sum j\le C T/\delta$, Jensen bounds the total by
$O(b^{-1/5}\log b)=o(1)$. This proves that all marked cells can
be discarded for the **raw upper risk bound**. The local result
will follow by bulk equivalence.

## 3. Projection on the remaining graph

Partition the graph into $O(1+T/\delta)$ consecutive pieces on
which the tangent angles have range at most $2\delta$, by partitioning
cumulative variation at increments of $\delta$ (assign large jump
points separately). Work on each piece with a frozen angle
$\theta_0$ from that piece, and set
$$
 Z_0=v_0X+w_0Y,\qquad Z_0^\perp=w_0X-v_0Y,
 \qquad (v_0,w_0)=(\sin\theta_0,\cos\theta_0).
$$
At a single location these are independent standard normals. At
any unmarked point the angles in an arc neighborhood of radius
$b^{-8}$ are within $3\delta$ of the frozen angle, even across a
piece boundary.

Write $z=Q^{-1}(\ell)\sim\sqrt{2b}$. With probability tending to
one, uniformly on all pieces,
$$
 |Z_0|\ge z-100\delta\sqrt b
 \quad\Longrightarrow\quad |Z_0^\perp|\le b^{1/4}.
$$
Indeed mesh each piece in arc time at spacing at most $b^{-8}$,
using $O(T b^8+T/\delta)$ points and the preceding oscillation
bound. At a mesh point independence bounds the joint exceptional
probability by
$C\exp(-z^2/2+O(\delta b)-c_1 b^{1/2})$ for some $c_1>0$.
Since $T e^{-z^2/2}=O(1/\sqrt b)$ and $\delta b=b^{1/5}$,
the union is negligible. This step avoids a first-order loss from
large fluctuations orthogonal to the projection.

**Claim.** For any fixed $\epsilon>0$, outside events of probability
$o(1)$, a raw miss at an unmarked point implies
$|Z_0|>z-\epsilon/\sqrt b$ on its piece.

To verify the geometry, write $\xi,\eta$ for fresh centered negative
and positive binomial counts in standard units. On each probability
axis measure displacement in units of its local proportion SD
$\sqrt{V/k}$, $k=n$ or $m$. In these coordinates the fresh index $I$ or
$I+1$ selects a negative pivot at
$\xi-X_n+o(1/\sqrt b)$ relative to $t$. The positive index $J$ or
$J+1$ selects a pivot at $\eta+Y_m+o(1/\sqrt b)$ relative to $r$.
This holds uniformly for $|\xi|,|\eta|\le 10\sqrt b$. Indeed at
any displacement $u$ up to $30\sqrt b$ the logit change is
$O(\sqrt b/b^{50})$, so the standardized empirical count changes
by $o(1/\sqrt b)$ apart from its mean shift $u$ when expressed
in the original SD units. Invert these count inequalities on each
axis. A single rank shift costs $O(b^{-50})$.

For clarity, the comparison of the two selected pivots can be
made **locally** even when an axis slope is very large. Inside
the rectangle of displacements at most $30\sqrt b$ the logit arc
change is $o(b^{-8})$. The graph written in the fixed displacement
units has tangent angles within $4\delta$ of $\theta_0$, since
the relative changes of the SDs are negligible. To test if a point
$(u,v)$ lies below the graph with $u\ge0$, follow the graph from
the origin to horizontal displacement $u$ or until it leaves through
the top. In the latter case it is already above the point. Otherwise
the chord slope lies between the extreme tangent slopes. For $u<0$
a lower-side exit must also be considered. If every admissible
slope $s$ satisfies $su>v$, a lower exit before reaching $u$ is
impossible by the same chord inequality at the exit. The reversed
argument treats points above the graph. Thus the upper event
$J\le p_{I+1}$ is ensured by
$$
 \sin\theta\,\xi-\cos\theta\,\eta
 >
 \sin\theta\,X+\cos\theta\,Y+o(1/\sqrt b)
$$
with enough slack for the uniform errors, for all angles in this
range. The lower event $J\ge p_I$ is ensured by the opposite strict
inequality, using positive index $J+1$ and negative index $I$.

Suppose $|Z_0|\le z-\epsilon/\sqrt b$. The observed projections
over the indicated range are at most $z-3\epsilon/(4\sqrt b)$
in absolute value for large $b$. Away from the near-extreme set
the crude rotation error $O(\delta\sqrt b)$ is absorbed by the
margin $100\delta\sqrt b$. Within it the error is at most
$O(\delta b^{1/4}+\delta^2\sqrt b)=o(1/\sqrt b)$.
For fresh variables take the frozen projection
$v_0\xi-w_0\eta>z-\epsilon/(2\sqrt b)$, truncate it at $4\sqrt b$
and restrict its orthogonal component to absolute value $b^{1/4}$.
The same rotation error estimate ensures the upper event. The
negative projection gives the lower event.

Each fresh region has probability
$(1+o(1))Q(z-\epsilon/(2\sqrt b))>\ell$ for large $b$. For Gaussian
variables this follows from independence and the normal tail ratio.
For binomials sum the relative mass approximation of §1 over the
region. Boundary cells cost only a shift $O(b^{-50})$ of the linear
thresholds in the Gaussian integral. This proves the claim.

## 4. Adding the smooth pieces without a union penalty

On a frozen piece let $d\tau=v_0^2 dx+w_0^2 dy$. Between two points
the covariance of $Z_0$ is at least $e^{-\Delta\tau/2}$ by convexity
of the exponential. Thus the **one-sided** maximum is stochastically
bounded by the maximum of one stationary OU process over the piece's
$\tau$ length. This Gaussian comparison follows on finite meshes by
interpolating the two covariance matrices and taking expectations
of a product of smooth decreasing approximations to the individual
acceptance indicators. Gaussian integration by parts gives a
nonnegative derivative toward the larger covariances since mixed
partial derivatives are nonnegative and the variances agree.
Pass to dense meshes. Use a union for the two directions on a piece.

Here is the required small-interval bound with its starting cost.
At threshold $u=z-\epsilon/\sqrt b$ put $p=Q(u)$ and
$f=(1-p/Q)_+$ in one dimension. The log inequality of
[constant note §2](path_tail_constant.md) can be sharpened by
Jensen under $\nu=f^2\mu/M$, writing
$\int U\,d\mu\ge\int (UM/f^2)\,d\nu$ for continuation $U$.
This replaces the prefactor $M$ by
$\exp[-{\rm KL}(\nu\Vert\mu)]$. The entropy is at most
$\int(f^2/M-1)^2d\mu=O(p)$ since
$\int(1-f)^2d\mu\le2p$ by a uniform-tail integral.
Also $M\to1$ and $\mathcal E(f)\sim p\log(1/p)$ by the
one-dimensional hazard integral. Hence on a piece of length $l$
the two-sided miss probability is at most
$$
 C p + (2+o(1))l p\log(1/p).
$$
Subdivide additionally at arc length $\sqrt T$ so these bounds are
uniformly small. The total starting cost is $O(p T/\delta)=o(1)$.
Freezing angles changes the sum of the lengths by $O(\delta T)$.
By [the deterministic length inequality](path_tail_constant.md)
their sum is at most $T+o(T)$. To see the endpoint term explicitly,
write the logit rectangle as $[-A,A]\times[-B,B]$ and extend to
its corners. Here $B-A=\log(m/n)+o(1)$ and
$A=\log n-O(\log b)$, $B=\log m-O(\log b)$.
If $m\ge n$, on either end the absolute potential is bounded by
$\int_0^{|B-A|} [1+(m/n)e^{-u}]^{-1}du=O(1)$, using
$|(\log V)'|\le1$. Thus the $x$ length suffices. If $m<n$ the
same estimate for $1-G$ bounds $|F-d|$ by $O(1)$ using $n/m$
in place of $m/n$. The endpoint difference now converts the $x$
length to the $y$ length. Empty intersections require no comparison.

The event of staying in the frozen two-sided band throughout any
piece is an intersection of symmetric Gaussian slabs. By the
[Gaussian correlation inequality, Royen's theorem](https://arxiv.org/abs/1512.08776)
on finite meshes, followed by dense approximation, the joint survival
is at least the product of the individual survival probabilities.
Their maximum failure tends to zero, so the resulting lower bound is
$\exp(-2c\, e^{\sqrt2\epsilon}+o(1))$. Let $\epsilon\downarrow0$
and use §§1–3. This gives the uniform claimed upper risk bound.

## 5. Attainment and local scores

For the diagonal all tangent angles equal $\arctan\sqrt{m/n}$. On the coupled
window the two scores equal the two normal tails of
$vX+wY$ with these constant weights up to a relative $1+o_P(1)$ at thresholds of interest.
Indeed the standardized graph is exactly linear there, so §3's pivot
comparison sandwiches either event between displaced half-planes with
offset error $o_P(1/\sqrt b)$. The region outside the count truncation
has probability $o(\ell)$ by Bernstein. The projected process is
itself stationary OU over length $T-O(\log b)$. The energy argument
of [constant note §§2–3](path_tail_constant.md) in one dimension
with two signs gives survival $\exp(-2c+o(1))$. Explicitly each
test function has energy $\sim\ell\log(1/\ell)$, squared source
norm $O(\ell)$ and squared distance from one $O(\ell)$. The same
Cauchy–Schwarz lower bound gives the sum of the energies to relative
$o(1)$, and the Hermite argument is unchanged. This proves attainment.

For $H,H^+$ use the bulk equivalence in §5 of the constant note with
$\ell=c/(Tb)$, for which $e^{-2b}=o(\ell)$ still holds.
Off the window the thin-strip bound of §1 applies. For the reverse
inequality use $H^+\le g(A)$. This finishes the proposed proof.

## 6. A finite counterexample at 95%

Equal sizes $n=m=5$ already rule out a literal finite-sample
least-favourable claim for the raw statistic. Calibrate to the
largest common cutoff with diagonal miss probability at most .05,
using strict rejection. The diagonal miss probability is $1/21$.
For the strictly concave ROC
$$
 R_\eta(t)=t+\eta t(1-t),\qquad 0<\eta\le .001 ,
$$
the same cutoff gives miss probability at least
$(14/252)(1-\eta)^5\ge .0552783$. The gap persists for arbitrarily
small positive $\eta$. Uniform negatives and positive placements
with CDF $R_\eta$ realize this example.

**Verification.** Write the five nonsentinel path values as a string.
Under the diagonal the 252 paths are equiprobable. The upper score
at $(t,t)$ is a degree-ten Bernstein polynomial with coefficients
$$
 c_k=\frac1{\binom{10}k}
 \sum_{i:\,0\le k-i\le p_{i+1}}\binom5i\binom5{k-i},
 \qquad i\in\{0,\ldots,5\},\quad p_6=5.
$$
The lower score is the upper score on the reversed, complemented
path at $1-t$. The minimum for 00004 equals that for 01111 by
coefficient reversal. Call it $a$. Exact rational subdivision at
midpoints to depth three gives $a>.155$, while evaluation at .4
gives $a<.158$. The six paths 00000, 00001, 00002, 00003, 00011
and 00111 have upper minima below .152 by evaluation at .4 or .6.
The paths 00005 and 11111 strictly dominate the two tied polynomials
in the interior. Every remaining path has upper minimum above .158
by the same subdivision. A Bernstein polynomial lies above its
smallest coefficient on each subinterval. The [exhaustive rational
check](experiments/path_tail_20261223/constant_checks.py) verifies
these inequalities and disjointness of the two rejection tails.

At cutoff $a$ exactly twelve paths miss. Any increase loses at least
two more, so $a$ is the calibrated level. Under the perturbation,
the twelve still miss because a binomial tail moves by at most
$5\eta/4$ by coupling. The two tied upper paths now fail strictly
at their interior minimizers because increasing $r$ strictly lowers
the score. Each path has probability at least $(1-\eta)^5/252$ by
the positive placement density bound. This proves the result.

The example concerns the exact discrete cutoff. A rounded or simulated
cutoff may move off the atom. It demonstrates why a continuum limit
cannot justify dropping the finite-sample checks in the roadmap.
