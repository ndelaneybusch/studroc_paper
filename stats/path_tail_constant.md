# Sharp worst-case calibration for raw and local path-tail scores

This note develops the [rate conjecture](path_tail_rate.md) for polynomial
imbalance. The key is to bound **survival**, rather than counting putative
independent excursions. The argument below is a proposed proof. It uses
continuous FPR, exact score evaluations and deterministic common levels.
It supplies a limit, not a finite-sample certificate.

## 1. Statement and implications

Use the two raw tails $A$, their inclusive extremal-CDF calibrations $H$
and their least monotone majorants $H^+$ from [the band notes](path_tail_band.md).
For $S$ equal to one of these pairs let $W_S(u)$ be the supremum over
continuous class score laws of the probability of a strict violation
$S_U<u$ or $S_L<u$ somewhere on the completed ROC. For $H$ this refers
to the tests before taking any interval hull. The inequalities below also
sandwich intermediate procedures that accept at least the direct tests
and at most the majorant band, with endpoint closure as discussed below.

Set
$$
 T=\log(nm),\qquad b=\log T,\qquad
 g(x)=x(1-\log x),\qquad \ell=c/(Tb^2),\quad c>0.
$$
Suppose $n,m\to\infty$ and $\log n/\log m$ stays bounded above and
away from zero. Then
$$
 \boxed{\quad W_A(\ell),\ W_H(g(\ell)),\ W_{H^+}(g(\ell))
       \ \longrightarrow\ 1-e^{-2c}.\quad}
$$
Consequently at fixed error $\alpha$ the supremal honest cutoffs satisfy
$$
 \ell_A^*\sim\frac{-\log(1-\alpha)}{2Tb^2},\qquad
 \beta_H^*\sim\beta_{H^+}^*\sim\frac{-\log(1-\alpha)}{2Tb}.
$$
Use monotonicity and constants just above and below the target to invert
the limit. At equal sizes this gives the conjectured factor $1/4$ in
the normalization of the rate notes. The local cutoff is larger by
a factor asymptotic to $b$. In the bulk the transformation itself
costs that factor. Its first-order benefit is concentrated where
the extremal distribution differs from a continuous uniform product.
On perfect separation, for example, $H_L^+=A_L$ and the initial zero
strip shortens by $(\log b+o(1))/n$ at these respective optimal levels.
The log-cutoff gain need not mean a large fractional width gain.

The proof has four parts. A Gaussian survival inequality handles any
deterministic clock path. A matching energy bound handles proportional
clocks. Count coupling transfers both to the raw scores. Finally the
local transformation is controlled separately in the bulk and at the
edges. Section 6 explains why a path-independent Poisson assumption
would be too strong.

## 2. A Gaussian survival inequality valid for every clock path

Let $X,Y$ be independent stationary standard Ornstein–Uhlenbeck (OU)
processes with correlation $e^{-|t-s|/2}$. Evaluate them at two
nondecreasing continuous clocks of total advances $T_1,T_2$.
Write $\mu$ for independent standard normal measure on the plane,
$Q=\bar\Phi$, $L=\log(1/\ell)$ and
$$
 S_\pm(x,y)=-\log Q(\pm x)-\log Q(\pm y),\quad
 D=\{S_+\le L,\ S_-\le L\}.
$$
Survival means that the pair stays in $D$ throughout the path.
One clock may be stationary on arbitrary subintervals. The starting
law is $\mu$. For each coordinate set
$\mathcal E_i(f)=\tfrac12\int(\partial_i f)^2\,d\mu$.

**Lemma 1.** For any $0\le f\le1$ vanishing off $D$, with square
integrable weak derivatives and $M=\int f^2d\mu>0$,
$$
 P(\text{survival})\ \ge\
 M\exp\{-(T_1\mathcal E_1(f)+T_2\mathcal E_2(f))/M\}.
$$

*Proof.* First monitor a finite ordered mesh. Its survival probability
is the integral of a backward recursion alternating multiplication by
$1_D$ and OU transitions. Replace the multiplier by one on $D$ and
$\epsilon>0$ outside. For a positive bounded continuation $u$ bounded
away from zero, run a transition at speeds $a_i\ge0$ for unit time,
denoting the evolving function by $u_s$. Its generator is
$\mathcal L=\tfrac12\sum_i a_i(\partial_{ii}-x_i\partial_i)$.
Gaussian integration by parts gives
$$
 \frac{d}{ds}\int f^2\log u_s\,d\mu
 =\frac12\sum_i a_i\int
 \big[(f\partial_i\log u_s-\partial_i f)^2-(\partial_i f)^2\big]d\mu .
$$
Integrate from positive time and take the limit at zero by boundedness
and strong continuity. For a zero speed the calculation uses only the
smoothed coordinate, or take positive speeds tending to zero.
Multiplication costs zero in this weighted log integral. Starting at
one, sum the lower bounds over the transitions. For the final function
$u$ use $\int u\ge\int f^2u$ and Jensen under $f^2d\mu/M$. Send
$\epsilon$ to zero, then take nested dense meshes by continuity and
closedness of $D$. This proves the lemma without a mixing assumption.

### An explicit test function

Take $f_\pm=(1-e^{S_\pm-L})_+$ and $f=f_+ f_-$. For a standard normal
$Z$, $-\log Q(Z)$ is rate-one exponential, so either $S$ has density
$s e^{-s}$ for $s>0$. Thus $M=1-o(1)$ and
$\|1-f_\pm\|_2^2=O(\ell L)$. For either sign and coordinate,
$$
 \mathcal E_i(f_\pm)=\tfrac12 e^{-2L}\int_0^L e^s
 \int_0^s h_\Phi(Q^{-1}(e^{-v}))^2\,dv\,ds
 \sim\tfrac12\ell L^2,\qquad h_\Phi=\varphi/Q .
$$
Indeed the squared hazard in the integrand is asymptotic to $2v$
at infinity by the normal tail bounds, and bounded near zero.
The two gradients have opposite signs coordinatewise, so
$\mathcal E_i(f)\le\mathcal E_i(f_+)+\mathcal E_i(f_-)$.
Uniformly over clock paths when $(T_1+T_2)\ell L^2=O(1)$,
$$
 P(\text{survival})\ge \exp\{-(T_1+T_2)\ell L^2-o(1)\}. \tag{1}
$$
The exact integral in the lemma also works at finite levels for the
Gaussian problem. It does not by itself certify the empirical band.

## 3. Proportional clocks attain the exponent

Take constant speeds $a_1+a_2=1$ bounded away from zero, for duration
$T_1+T_2$. Set $\mathcal E=\sum a_i\mathcal E_i$, with bilinear form
$\mathcal E(u,v)$, and put $d=\ell L^2$. The infimum of
$\mathcal E(u)$ over unit-norm functions zero outside $D$ is
$(1+o(1))d$. Here is a proof of the lower bound. The upper bound
follows from the test function above.

It suffices to consider $\mathcal E(u)\le2d$. Changing sign if needed,
Gaussian Poincaré gives $\|u-1\|_2=O(\sqrt d)$ since the speeds are
bounded below. Within $\{S_\pm<L\}$ put
$$
 k_\pm=-\mathcal L(1-e^{S_\pm-L})
 = e^{S_\pm-L}\sum_i a_i h_\Phi'(\pm x_i)
$$
and set it to zero elsewhere. The identity uses
$h_\Phi'=h_\Phi(h_\Phi-x)$ and $0\le h_\Phi'\le1$ (the upper
bound follows from nonnegativity of the variance of a normal
conditioned above $x$). Hence $\|k_\pm\|_2^2=O(\ell L)$.
Integration by parts gives
$$
 \mathcal E(u,f_\pm)=\int u k_\pm\,d\mu,\qquad
 \mathcal E(f_\pm)=\int f_\pm k_\pm\,d\mu .
$$
For the first identity one can extend $1-e^{S_\pm-L}$ smoothly
past $S_\pm=L$ and flatten it beyond $L+1$. The test function $u$
and its weak gradient vanish almost everywhere outside the sublevel
set. The same argument applies with $f_\pm$ in place of $u$.
The difference between the two integrals is
$O(\sqrt d\sqrt{\ell L})=o(d)$. For $v=f_++f_-$ this implies
$\mathcal E(u,v)\sim d$ while $\mathcal E(v)\le(1+o(1))d$
by the opposite gradients. Cauchy–Schwarz proves the lower bound.

**From energy to survival.** For clarity, let $P_\delta$ denote the
constant-speed OU transition and $K_\delta=1_D P_\delta 1_D$.
On an equally spaced mesh of $j$ intervals of length $\delta$,
survival is $\langle 1_D,K_\delta^j1_D\rangle\le\|K_\delta\|^j$.
For fixed $L$ and speeds,
$$
 \liminf_{\delta\downarrow0}\frac{1-\|K_\delta\|}{\delta}
 \ge \inf_{\|u\|_2=1,\,u=0\text{ off }D}\mathcal E(u).
$$
To see this, expand in normalized product Hermite polynomials. Degrees
$(k_1,k_2)$ have eigenvalue $e^{-\delta\lambda}$ with
$\lambda=(a_1 k_1+a_2 k_2)/2$, by the Gaussian transition formula.
The energy weights are $\lambda$ by differentiation, also giving
the Poincaré inequality above. The transition is positive semidefinite.
The left quotient minimizes the form with weights
$(1-e^{-\delta\lambda})/\delta$ on the indicated unit sphere.
For bounded-energy near-minimizers the squared norm above frequency
$K$ is at most $C\delta/(1-e^{-\delta K})$. Finite-dimensional
subsequence extraction and then $K\to\infty$ give a strong limit
of norm one supported on $D$. Taking finite partial sums first
proves the claimed lower bound, with finite limiting energy giving
square-integrable weak derivatives by polynomial truncation.
Send the monitoring mesh to zero at each fixed problem size.
Together with (1) this proves
$$
 P(\text{survival})=\exp\{-(T_1+T_2)\ell L^2+o(1)\} \tag{2}
$$
when the exponent stays bounded. No Poisson limit for a number of
crossings is required.

## 4. Transfer to the empirical experiment

Write $k$ for either sample size. Use independent uniform count
processes as in the band notes, with opposite standardization signs
for the two axes. The upper-tail product uses $Q(X)Q(Y)$, the lower
uses $Q(-X)Q(-Y)$. We first work on the logit intervals
$$
 [-B_k,B_k],\qquad B_k=\log k-100\log T .
$$
Both are eventually nonempty, and throughout them the binomial
variance is at least a constant times $T^{100}$. The large exponent
simplifies a coupling proof. It is not a recommended numerical trim.

### 4.1 Uniform coupling and resolution

Over these intervals one can jointly realize the standardized counts
and two independent stationary OU processes with sup error
$o_P(1/\sqrt b)$. Here are details to make the mesh and tail errors
explicit.

1. Partition each interval into equal logit steps of size comparable
   to $T^{-2}$, so there are $O(T^3)$ steps. Use the sequential
   binomial quantile coupling of [rate notes §2](path_tail_rate.md).
   For successive probabilities $p<q$, the standardized conditional
   mean is $\rho Z_p$, $\rho=\exp(-\Delta/2)$, and the innovation SD
   is $\sqrt{1-\rho^2}\sqrt{(k-D_p)/(k(1-p))}$. This identity holds
   also above probability one half. With probability tending to one
   all grid counts in standard units and all driving normals are
   bounded by $4\sqrt b$ by the binomial Bernstein and Gaussian
   bounds and a union. On these histories the extra square root differs
   from one by $O(\sqrt b\,T^{-50})$. Conditional increment variances
   are at least a constant times $T^{98}$, since
   $q-p\asymp p(1-p)T^{-2}$. The conditional Berry–Esseen error is
   $O(T^{-49})$. The normal density within one unit of the innovation
   is at least $T^{-10}$ for large $T$, so inverse-CDF coupling costs
   at most $T^{-30}$ per standardized innovation. The initial count
   has the same or better bound. Summing step errors suffices.
2. Fill the grid conditionally with the original count and OU laws.
   For the count process $(D_p-kp)/(1-p)$ is a martingale in $p$.
   Multiply its increment over a cell starting at $p$ by
   $\sqrt{(1-p)/(kp)}$. Its terminal value equals
   $Z_q/\rho-Z_p$. This is a sum of independent centered terms,
   variance $O(T^{-2})$ and individual absolute bounds $O(T^{-50})$
   by the cell size and variance floor. Its fourth moment is
   $O(T^{-4})$ by expansion. Doob's fourth-moment inequality and a
   union over cells make the maximum oscillation below $1/b$ with
   probability tending to one, up to the $O(T^{-2})$ relative change
   of normalization. The same proof for the OU process uses the
   martingale $e^{s/2}X_s$ with cell-relative scaling and Gaussian
   fourth moments. In particular the OU oscillation over any fixed
   multiple of one mesh step is $o_P(1/\sqrt b)$.
3. Throughout this range the inclusive binomial tails differ from
   normal tails at the count by $O(T^{-50})$ by Berry–Esseen and
   the maximal atom bound. At arguments bounded by $4\sqrt b+1$,
   the normal tail exceeds $T^{-11}$ eventually, and its log derivative
   is $O(\sqrt b)$. Both products therefore agree with the OU products
   up to uniform multiplicative $1+o_P(1)$. Either one-sided count
   convention is harmless here.

### 4.2 The portions outside the coupling window

For raw cutoffs comparable to $\ell$ it suffices to bound the product
on each of the four end strips. In the partition of the local lemma
of [rate notes §1](path_tail_rate.md), the short coordinate of such a
strip uses $O(b^5)$ cells. Its central logit portion outside the
window has length $O(b)$ and the remaining end cells cost $O(b^5)$.
The full other coordinate needs $O(Tb)$ cells. Group visited boxes by
short cell as in §4.1 of those notes. For $j$ boxes in one row the
error in one direction is at most
$Cj\ell[1+\log(1/(j\ell))]$ by conditioning on the short infimum
and a dyadic sum. Here $j\ell=O(1/b)<1$ so the function is concave
and increasing throughout the required range. Jensen over the rows
gives total error $O((\log b)/b)=o(1)$. This is uniform in the graph.
The row argument is essential when one axis is near the boundary
and the other traverses its full length.

### 4.3 Upper bound and attaining staircases

On the central rectangle the raw scores dominate the corresponding
count products. This coupling holds simultaneously: at any cut the
positives preceding negative $D_t$ have placement at most $t$,
and those before negative $D_t+1$ include all such positives.
At a vertical jump no negative pivot equals its deterministic location
almost surely, so all intermediate heights work as well. Traverse the
completed population graph in logit coordinates, extending the central
portion monotonically to opposite corners if necessary. Its clocks
are deterministic. By (1), §4.1 and §4.2, the total raw failure
probability is at most $1-\exp(-2c)+o(1)$ since
$2B_n+2B_m=2T-O(b)$ and $\ell L^2\sim c/T$. Formally apply (1) at
$(1+\epsilon)\ell$ then let $\epsilon\downarrow0$.

For the reverse bound take proportional clocks across this rectangle.
Their speeds as fractions of total travel stay bounded below. Place
jump tops $(t_i,r_i)$ along this straight logit segment with both
logit spacings comparable to $T^{-2}$. Start the ROC at zero, jump
to $r_i$ at $t_i$, and finish at one by a terminal jump. Continuous
score laws realize each such finite staircase. Denote observed counts
by $D_i,E_i$. On an event of probability tending to one, all counts
are within $4\sqrt b$ standard deviations of their means. Adjacent
means are at least order $T^{48}$ standard deviations apart.
For fresh counts at any internal top, concentration therefore gives
$$
 A_U(t_i,r_i)=P_{t_i}(I\ge D_i)P_{r_i}(J\le E_i)+o(\ell)
$$
uniformly. Indeed $D_{i-1}<I<D_{i+1}$ and $J>E_{i-1}$ except with
exponentially small probability, leaving exactly the product event.
At the corresponding foot,
$$
 A_L(t_i,r_{i-1})=P_{t_i}(I\le D_i)P_{r_{i-1}}(J\ge E_{i-1})+o(\ell).
$$
Here the same negative window and $J<E_i$ suffice. The anchor at
$I=D_i$ still reads $E_{i-1}$. Omitting the first and last indices
leaves every point within a bounded number of mesh steps. By the
oscillation estimate the two sets of products track the two continuous
OU products to relative $1+o_P(1)$. Apply (2) at $(1-\epsilon)\ell$
and let $\epsilon\downarrow0$. This proves the raw limit, including
both directions, without requiring the two directions to be independent.

## 5. Local calibration has a different scale

Let $\beta=g(\ell)$. The deterministic sandwich of [band notes §7](path_tail_band.md)
gives $A\le H\le H^+\le g(A)$ coordinatewise. Thus the attaining
staircases already give the required lower risk bound for both
recalibrations. It remains to prove sufficiency. This is where a
uniform argument using just $H\ge A$ would lose a factor of $b$.

**Bulk equivalence.** Where both binomial variances exceed $b^4$,
for any fixed $a>0$ the extremal null CDF satisfies uniformly
$$
 P_{t,r}(B_\bullet\le a\ell)=(1+o(1))g(a\ell).
$$
For example put $X=P_t(I\ge D),Y=P_r(J\le E)$ for the upper direction.
The difference between $B_U$ and $XY$ is between zero and
$t^n+(1-r)^m\le 2e^{-b^4}$. Reflect for the lower direction.
Couple $X,Y$ to independent uniforms by randomizing within the
binomial tail atoms. Except for uniforms smaller than $e^{-2b}$
each inclusive tail is between its randomized value and $1+o(1)$
times that value. To verify this, the outermost relevant count is
within $3\sqrt b$ standardized units on the rare side by Chernoff.
The mass-to-tail ratio there and inwards is $O((1+\sqrt b)/b^2)$
by the Stirling comparison in rate notes §1 (on the other side use
the maximal atom bound). Thus the discarded probability is
$o(g(\ell))$. Integrate the independent uniform product and use
$g((1+o(1))a\ell)\sim g(a\ell)$. This proves the assertion.
Consequently $H<\beta$ here implies $A<(1+\epsilon)\ell$ for all
large sizes. This argument uses only the threshold and works even
when the observed $H$ is nonmonotone.

**Thin strips.** If either variance is at most $b^4$, the associated
probability $p$ satisfies $\min(p,1-p)\le2b^4/k$. In each such strip
there are only $O(b^5)$ deterministic cuts needed for a constant-factor
bound on the *raw* minimum, regardless of travel on the other axis.
Partition from $\beta/k$ to $2b^4/k$ at logit spacing at most $b^{-4}$
and reflect. Include the outermost cells of length $\beta/k$.
Within any cell the probability of **any** binomial count event
at one parameter is at most a constant times its probability at
another plus $O(\beta)$. In the outer cells use a common-uniform
coupling. Else truncate the rare count (or failures) at $4b^4$
with omitted probability $e^{-\Omega(b^4)}$, then use the bounded
log-likelihood ratio from the derivative $j-kp$ in logit coordinates.
The comparison works in either direction, also for functions in $[0,1]$.

For each direction and cell take the point of the completed graph
in that closed strip most adverse in the **other** coordinate
(e.g. largest $r$ for the upper score when $t$ is in the cell).
This choice is deterministic for a fixed population. By monotonicity
in that other coordinate and the binomial comparison in the cell,
a raw score below $\beta$ anywhere implies a raw score at most
$C\beta$ at the selected point. By the pointwise product bound and
a union, the error is $O(b^5 g(C\beta))=o(1)$. Since $H\ge A$,
this suffices. Together with the bulk result and the raw theorem
it proves the local limits. The same lower bound persists after
taking closed interval hulls between the two procedures because the
raw band at $\ell$ is closed and monotone and already misses strictly.

## 6. Equal travel does not imply equal risk

The constant can be sharp for the supremum while the proposed
shape-independence in the flux heuristic fails. At equal sizes let
$B=B_n=B_m$. In the same central square take a broken line from
$(-B,-B)$ to $(B-1,-B+1)$ to $(B,B)$, again placing jump tops at
intervals of total logit travel comparable to $T^{-2}$. End the
staircase as before. Even the slower coordinate has logit spacings
at least order $T^{-3}$, so all central corners remain well
separated in count units. Both clocks travel exactly as far as for
the attaining straight path.

On each leg one coordinate travels only one logit unit. Use the row
bound of §4.2 grouping by that coordinate, with $O(b)$ short cells
and $O(Tb)$ total cells. The few boxes at the bend can be assigned
to either enlarged strip. Including the outer ends, the entire miss
probability at $c/(Tb^2)$ is $O((\log b)/b)=o(1)$. This even bounds
the product-envelope miss probability. The proportional path instead
has limiting raw miss probability $1-e^{-2c}$. The slow clock can
keep the same atypical realization through many fast-axis excursions.
A local flux calculation alone cannot rule out that clustering.

## 7. The smooth effective length has a sharp deterministic maximum

This is a separate statement about the local correlation calculation
in [rate notes §6](path_tail_rate.md), not an extreme-value theorem for
a class of smooth ROCs. Put $x=\operatorname{logit}t$,
$y=\operatorname{logit}R(t)$, $V(x)=1/(4\cosh^2(x/2))$ and $s=dy/dx$.
With $v,w$ the horizontal and vertical standard deviation weights of
[band notes §6](path_tail_band.md),
$$
 w^2=\frac{1}{1+(m/n)s^2 V(y)/V(x)},\qquad
 I=\int v^2\,dx+w^2\,dy .
$$
For any monotone absolutely continuous graph in a common logit square
$[a,b_0]^2$, $I\le b_0-a$, attained by the diagonal. This needs
neither concavity nor balance. Extend any partial graph to the square
corners by monotone segments. Vertical and horizontal segments have
zero cost by the limiting weights.

To see the loss explicitly put $d=y-x$,
$G(x,u)=[1+(m/n)V(x+u)/V(x)]^{-1}$ and
$F(x,d)=\int_0^d G(x,u)\,du$. Then
$$
 dI=dx+w^2(s-1)dx\le dx+G(x,d)\,d(y-x)
 =dx+dF-F_x\,dx .
$$
The inequality uses that $w^2$ decreases with $s$ and equals $G$
at slope one. The partial derivative
$$
 F_x=\int_0^d G(1-G)
 \left[\tanh((x+u)/2)-\tanh(x/2)\right]\,du
$$
is nonnegative for **either** sign of $d$. On a vertical segment
the upper bound $dx+G\,d(y-x)$ is nonnegative as well.
The potential vanishes at both square corners. This proves the
claim, with strict loss for a nontrivial departure from the diagonal
on a fixed window. For endpoints in a rectangle the corresponding
bound is $\Delta x+\Delta F$. A separate loss comes from each of
slope mismatch and displacement from the diagonal.

One cannot infer finite-sample stochastic ordering of the supremum
from this length. Sharp changes of $v,w$ on the excursion scale,
growing windows and binomial averaging are not controlled by the
deterministic inequality.

### Size of the leading-term approximation

The [quadrature check](experiments/path_tail_20261223/constant_checks.py)
integrates out one coordinate in the energy of a single sign:
$$
 \frac{2\mathcal E_i(f_+)}{\ell L^2}=
 \frac{1}{L^2}\int_0^L h_\Phi(Q^{-1}(e^{-v}))^2(1-e^{v-L})\,dv .
$$

| $L$ | 5 | 10 | 20 | 50 | 100 | 500 |
|---|---:|---:|---:|---:|---:|---:|
| Ratio | .466 | .647 | .783 | .893 | .939 | .985 |

Even the Gaussian test-function energy approaches its leading
term slowly. This ratio is neither the actual crossing probability
nor a finite-sample multiplier for the proposed level.
