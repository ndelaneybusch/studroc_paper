# Frey bands for ROC curves

A Frey band here means a composition of two prespecified order-statistic
rectangles optimized for a declared loss. There is no unique Frey ROC
band without that loss. The [optimization notes](frey_ell_plan.md) give
the class gradients, reference-law integrals and exploratory probes.
The benchmarks below price perfect separation for both continuum and
grid output. For the cost of using a Frey band as a localized floor,
see [the hybrid area objective](frey_ell_plan.md#81-objective).

## Construction and guarantee

Write $n=n_0,m=n_1$. For each class choose nondecreasing lower and upper
vectors $l^c,h^c$ in $[0,1]$ with $l^c\le h^c$. Let $H_c$ be the probability
that every ordered uniform falls between the corresponding limits.
Require $H_0H_1\ge1-\alpha$ before inspecting the evaluation ranks.
Use the count recursion and index gathers of [ELL §§2.4–2.7](ell_band.md),
including sentinels and the pin at one. On the joint pivot event every
threshold is bracketed, hence the simultaneous error is at most $\alpha$
by independence. At bounds equal to zero or one, impose count constraints
at initialization or termination, skipping zero-length transitions.
Calibration is a real-arithmetic statement. A numerical certificate needs
a lower enclosure for the product. Neither convergence of an optimizer
nor a small gradient residual supplies it.

For asymmetric bounds compute directional guarantees separately.
If $H_c^-$ and $H_c^+$ retain only lower and only upper constraints,
respectively, the upper-edge miss is bounded by $1-H_0^-H_1^+$ and
the lower-edge miss by $1-H_0^+H_1^-$. These follow by deleting unused
constraints from the gather proof. They can be imposed jointly as convex
constraints by log concavity. A hybrid using this floor inherits the
[transfer inequality and exterior failure](hybrid_band.md), even if the
floor optimization is exact.

## Exact optimum for separation within the product class

Let $S$ be the path with every positive above every negative. On $S$
the continuum upper edge is one, and the lower edge jumps from zero
to $l^1_m$ just after $h^0_1$, before the terminal pin. Thus minimizing
area is equivalent to maximizing $(1-h^0_1)l^1_m$. Define
$a=(1-h^0_1)^n,b=(l^1_m)^m$. The two constraints alone imply
$H_0\le1-a,H_1\le1-b$. Equality is achieved by releasing every other
constraint to zero or one. Hence the global optimum has area
$$
 W_{\rm prod}=1-a^{1/n}b^{1/m},\quad
 (1-a)(1-b)=1-\alpha,\quad
 \frac{1-a}{na}=\frac{1-b}{mb}.
$$
Indeed set $u=-\log(1-a),v=-\log(1-b)$. The log objective is
$\log(1-e^{-u})/n+\log(1-e^{-v})/m$, strictly concave on the positive
budget line $u+v=-\log(1-\alpha)$ with value tending to minus infinity
at either end. The derivative equation gives a unique scalar root.
For small $\alpha$, $a:b\sim m:n$. The smaller class gets more error
than the square-root allocation suggests in this particular loss.

This extreme design is instructive. Its lower edge is zero before the
terminal pin on every path with a negative above the highest positive.
The upper edge is always one. On $S$ the entire error from ELL's extra
constraints can be priced by substituting $\gamma_0,\gamma_1$ for $a,b$.
An optimizer trained only on fully separated data can be nearly useless
on nearby paths.

## Sharp benchmark over all deterministic rank procedures

On $S$ every honest deterministic rank band must have $U=1$ and,
for $0\le t<1$, must satisfy
$$
 L(t)\le L_*(t)=
 \begin{cases}
 0,&z\ge\alpha,\\
 [(\alpha-z)/(1-z)]^{1/m},&z<\alpha,
 \end{cases}\qquad z=(1-t)^n.
$$
Moreover the entire boundary is jointly attainable on this path.

**Proof.** Perfect population separation forces the upper edge.
For any truth with $R(t)=r$, separation requires either no negative
above the threshold or every positive above it. The union has probability
$z+(1-z)r^m$. This maximum is attained by continuous scores in four
disjoint blocks, ordered high to low as positive mass $r$, negative
mass $t$, positive mass $1-r$, negative mass $1-t$. The quantile at
the cut is the top of the last block. If $L(t)>L_*(t)$, choose $r$
strictly between them. The band then fails with probability greater
than $\alpha$. Conversely report $[L_*,1]$ on $S$ and the vacuous band
elsewhere, pinning both edges at one at the terminal point. For a fixed
truth that misses, any one violating $t$ gives $P(S)<\alpha$ by the
same union bound with the intersection subtracted. No union over
thresholds is needed. This proves simultaneous attainability.

Consequently $1-\int_0^1 L_*(t)\,dt$ sharpens the separated-path area
bound in [theory §9](fiducial_band_theory.md). It measures an intrinsic
cost even when one can abandon class rectangles. The product optimum
touches this frontier in the right limit at its jump because
$b=(\alpha-a)/(1-a)$. It pays extra area on both sides of that contact.
For balanced classes of size $n$ the sharp area is asymptotic to
$2\log(1/\alpha)/n$, versus $2\log(1/a)/n$ for the product optimum,
$a=1-\sqrt{1-\alpha}$. To see the first claim, the initial zero strip
has length $1-\alpha^{1/n}$ and the remaining baseline height deficit
is $1-\alpha^{1/n}$. The excess area beyond these contributions is at most
$$
 n^{-2}\int_0^\alpha \log\!\frac{\alpha(1-z)}{\alpha-z}\,\frac{dz}{z}
$$
by $1-e^{-x}\le x$ and the substitution $z=(1-t)^n$. The integral is
finite by linear behavior at zero and an integrable logarithmic singularity
at the other end. This benchmark cannot simply be spliced into an
existing band that already spends error on other paths.

## Optimizing on a fixed reporting grid

On a grid the negative bounds enter the step area only through the
indices they select. This makes the outer problem discrete. By
[ELL §4.5](ell_band.md#45-calibration-for-a-fixed-reporting-grid-proposed),
enumerate pairs of nondecreasing grid vectors $\bar l,\bar h$ with
$\bar l_i<\bar h_i$. Use $\bar l_i\ge t$ for the upper gather and
$\bar h_i\le t$ for the lower gather at interior knots. Equality in
the latter is safe because a uniform pivot hits a fixed knot with
probability zero. Keep the usual endpoint conventions.

For each pair compute the negative noncrossing probability $\bar H_0$.
Discard it if $\bar H_0<1-\alpha$. Otherwise the remaining problem
minimizes a linear combination of positive bounds plus a constant
under $H_1\ge(1-\alpha)/\bar H_0$. This is a
[convex problem](frey_ell_plan.md#12-convexity) for any fixed
reference law. The enumeration allows a free class split and handles
an optimum at a knot that the strict lower gather could only approach.
Its combinatorial cost limits exhaustive use to small samples.

**Separation.** On $S$, suppose the lower edge first rises at an
interior knot $t_k$. Its height is $l^1_m$. Put $a_k=(1-t_k)^n$.
The first negative pivot must be bounded above by $t_k$, so
$\bar H_0\le1-a_k$. The last positive pivot gives
$H_1\le1-(l^1_m)^m$. Releasing every other constraint attains both
bounds. Thus the minimum product-band area on $S$ is
$$
 1-\max_{k:\,0<t_k<1,\ a_k<\alpha}
 (1-t_k)\left(\frac{\alpha-a_k}{1-a_k}\right)^{1/m},
$$
taking an empty maximum as zero. Each candidate touches the sharp
frontier $L_*$ at one knot and holds that height until the terminal
pin. A deterministic rule allowed to return the vacuous band off $S$
can instead take $L_*$ at every knot by the same single-witness proof
as above.

## Certifying a reference-area optimization

For expected continuum area use the bilinear formula in
[§2 of the optimization notes](frey_ell_plan.md). Write it as
$A(x,y)=c+p^Tx+q^Ty+x^TBy$ in the two classes' bound vectors.
For fixed reference probabilities a global certificate is available
even with a free class split. Partition the negative vector into boxes
$[d,e]$. On each box minimize the affine Taylor expansion at
$x_0=(d+e)/2,y_0=\mathbf1/2$ over the joint feasible set. Subtract
$$
 \frac14\sum_i(e_i-d_i)\sum_j|B_{ij}|
$$
from a certified lower bound for this convex subproblem. This bounds
the original minimum from below because the omitted term is exactly
$(x-x_0)^TB(y-y_0)$. Keep the smallest live lower bound and the best
verified feasible area. Prune boxes whose lower bound exceeds that area.
With exact subproblem solves, feasible minimizers of the affine problems
also give upper bounds within twice the displayed tolerance per box.
Thus refining only one class to vanishing mesh closes the gap. This is
a small-sample benchmark with exponential worst-case cost. Numerical
quadrature error in the reference matrix must also be enclosed for a
rigorous certificate. For step output use the discrete search above.
