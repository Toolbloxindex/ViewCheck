# A fixed fan-beam control for the Helsinki wedge

The task is to place k new physical sources so that the largest gap between ray-line directions, at the worst point of a centered disk, is as small as possible. This is a comparator for data-adaptive acquisition. The criterion ignores image content, directional prevalence, dose, travel time, finite detector interpolation and reconstruction error. It certifies the stated angular geometry only.

The [HTC paper](https://doi.org/10.3934/ammc.2023010) and [FIPS description](https://fips.fi/data-challenges/helsinki-tomography-challenge-2022/) give the nominal 35 mm disk radius, 410.66 mm source radius, 553.74 mm source-detector distance, 0.2 mm binned pitch and the half-degree step. The experiment has varying object centers. Use a fixed **nominal centered support**, with no estimation from any held truth. The ideal fan is continuous. The nominal tangent intercept at radius 35 mm is under 48 mm from detector center, inside the outer sampled channels.

Geometry-based angle selection and angular completeness have extensive precedent. See [Lin et al.](https://arxiv.org/abs/2407.12963) for CAD edges and angular diversity, [Schneider and Maier](https://arxiv.org/abs/2605.24023) for soft local coverage and discrete optimization, and [Batenburg et al.](https://ir.cwi.nl/pub/21075/21075D.pdf) for adaptive binary tomography. The restricted two-dimensional minimax calculation here serves as a strong, inexpensive control. No first-use claim.

## Result and table

Use degrees for angles and radians within trigonometric differentiation. Scale lengths by the source radius and write ρ=35/410.66. At every x with |x|≤ρ take the **unoriented** lines from x to the chosen sources. Sort their directions modulo 180°. Let G be the maximum circular gap, maximized over x. Half of G is the worst distance from an arbitrary desired line orientation to the nearest observed line through its point.

Assume the fixed source arc contains 0°,0.5°,...,L°, with L one of 30°,40°,...,90°. Let D=180°−L and k∈{1,2,3,4}. Define

$$
F(d)=d+2\arctan\frac{\rho\sin(d/2)}{1-\rho\cos(d/2)},\qquad
W(d)=d+2\arctan\frac{\rho\cos(d/2)}{1+\rho\sin(d/2)} .
$$

**Theorem.** Among all k extra physical sources on the full circle at arbitrary real positions, the minimum G is

$$
\min_{0\le w\le D}\max\{F((D-w)/k),W(w)\}.
$$

The minimizer is the unique equalizer. Place source i at L+i(D−w)/k, i=1,...,k. For positions restricted to the native half-degree lattice, set h=0.5°. Minimize

$$
\max\left\{ F\left(h\left\lceil(D-w)/(kh)\right\rceil\right),W(w)\right\}
$$

over w=h,2h,...,D−kh. Use k direct intervals summing to D−w whose sizes differ by at most h. The last source is at 180°−w. These optima allow competitors to choose either physical half-turn independently for every added source. A source from the opposite half-turn generally gives different rays.

[The table](fan-gaps.csv) has all 28 cases, plus nearest-step uniform central gaps and continuous optima. Every offset is measured in the acquisition sense **from the first row of the wedge**. With initial row b and 720 distinct row directions, the native row is (b+2 offset) mod 720. Choose one consistent zero-angle exposure when a scan includes both 0° and 360°. Any coarser candidate set needs its own optimization. Schedules for k and k+1 need not nest.

For L=90°, k=4 the optimal lattice offsets are 109.5°, 129°, 148.5°, 168°. G is 21.605°. Uniform center spacing gives 108°, 126°, 144°, 162° and G of 27.498°. This difference alone cannot establish improved hole recovery.

## Geometry

For a projective angle α with physical source sign s∈{+1,−1}, a real lift of the local line angle is

$$
\phi(\alpha,s;x)=\alpha+\arg(1-s x e^{-i\alpha})
$$

using complex coordinates. Its displacement has magnitude at most γ=arcsin ρ<4.9°. For fixed s its derivative with respect to α lies in [1/(1+ρ),1/(1−ρ)]. Indeed the derivative is the real part of 1/(1−s x exp(−iα)), whose extremal values on the disk occur on the corresponding real diameter. Same-sign sources therefore keep their order and the displacement is Lipschitz with constant q=ρ/(1−ρ).

For two actual source bearings a positive directed angle b apart, the largest lifted difference over x is

$$
2\operatorname{atan2}\bigl(\sin(b/2),\cos(b/2)-\rho\bigr).
$$

To see this, the gradient of the difference cannot vanish in the observation disk. Its two bearing gradients are rotated signed vectors proportional to (S−x)/|S−x|², different for the two distinct sources by injectivity of inversion. On x=ρ exp(iψ), each bearing derivative with respect to ψ is (ρ²−ρ cos(ψ−β))/(1−2ρ cos(ψ−β)+ρ²), a strictly decreasing function of the cosine of the bearing offset. The two derivatives agree only at the two arc midpoints. Evaluating there gives the larger value at the radial midpoint of the directed arc, as stated. This formula is strictly increasing with b.

For a consecutive projective pair at central separation d, the maximizing lifted gap is F(d) for equal signs. For opposite signs use b=180°+d and subtract 180°, giving W(d). Both are increasing. Moreover W(d)>F(d) for d≤82°, because cos(d/2)−sin(d/2)>ρ. At either maximizing point, the endpoints spread symmetrically by half the excess over d. The endpoints can cease to be neighbours if some other line moves inside the gap. This issue is addressed below.

## Proof of optimality

The construction has a single change of sign, from the last extra position to the image at 180° of the first wedge source. Its final gap w exceeds 9.8° for the best lattice schedule in every row of the table. The continuous equalizer also has w>9.8° since W(9.8°)<F((D−9.8°)/k). All other gaps have equal signs. Order is preserved throughout the disk, so the stated expressions give actual maxima. The half-degree interior wedge gaps are too small to dominate.

For a lower bound consider any strictly better candidate. Let m be the lattice construction's value rounded upward to the next 0.01°. For the continuous problem this is also an upper bound because lattice schedules are allowed. The following finite inequalities hold, with a reproducible rational check below.

* m<82°, and H=D−km≥3.5°.
* If H<9.8°, then m≤28°, D−(k−1)m>19.6° and F((D−9.8°)/k)>m.

At the center every gap is at most m. Since D>km, the candidate must use all k positions strictly inside the missing projective interval (L,180°), each at a distinct projective angle. Otherwise at most k gaps cover D. Therefore every one of the k+1 central missing-interval gaps is at least H.

Suppose first every such gap is at least 9.8°. The displacement bound ensures no order changes. The first endpoint L has positive sign and the endpoint 180° negative sign, representing the 0° source. Thus at least one pair has opposite signs. Designate one such gap w. It costs W(w). Every other gap d costs at least F(d), since d≤m<82°. The largest among those k gaps is at least (D−w)/k or its ceiling on the lattice. This proves the claimed lower bound in this case.

It remains to exclude candidates with a gap under 9.8°. The finite inequalities give m≤28° and show at most **one** such gap can occur among the k+1 gaps, since any two sum to at least D−(k−1)m>19.6°. One of the other gaps has width d≥(D−9.8°)/k, hence F(d)>m. Consider a point x maximizing the lifted difference of this pair. Only one side can be threatened by rays entering the gap. Indeed a line with central separation at least 9.8° from the nearer endpoint cannot enter from that side by displacement. Wedge-interior rays next to an endpoint on the same wedge preserve order with that endpoint. Any other possible entrant must lie across the single small gap, at central separation t≥H≥3.5° from the endpoint on that side. These statements apply in a lift centered on the chosen pair.

* For equal signs, x lies on the radial line of the gap midpoint. At that midpoint displacement is zero for both signs. The endpoint displaces outward at most qd/2. An entrant could displace inward at most q(t+d/2). Their sum is bounded by q(t+d)<t because d≤28° and t≥3.5°. So the gap F(d)>m persists.
* For opposite signs, choose the point attaining W(d). The unthreatened endpoint spreads outward by (W(d)−d)/2>4.5°. A possible entrant on the threatened side can penetrate inward from the original endpoint by at most γ−3.5°<1.4°. Thus an empty interval of length greater than d+3.1° remains. Since F(d)−d<3° for d≤28°, this is larger than m as well.

Both cases contradict improvement. The finite inequalities are specific to the nominal radius, existing arc and budgets. Extending the formula to arbitrary radii, beam geometries, widths or larger budgets would require another argument.

## Verification

Run the following offline from this directory. The table generator and certificate checker use the Python standard library. The separate Cartesian replay requires NumPy.

```text
python -B fan_gaps.py
python -B check_fan.py
python -B test_fan.py
```

The checker derives rational enclosures for π using Machin's identity, then bounds sine and cosine by Taylor terms with outward rounding. Half-angle tangents preserve order and equal sin(d/2)/(cos(d/2)−ρ) for F and (sin(d/2)+ρ)/cos(d/2) for W. This independently checks the finite inequalities above, the lattice objective values and the minimizing choices across [6,650 possible designated switch lengths](fan-certificate.log). The continuous equalizer's printed coordinates come from numerical bisection. The analytic equalizer argument supplies optimality.

The [independent Cartesian replay](fan-cartesian.log) forms all lines from actual source coordinates, sorts modulo π and checks the gap witnesses on the rim for 84 designs. It also samples 450 adverse near-swap schedules with both physical signs. Sampling is a secondary implementation check. The lower bound rests on the argument above.
