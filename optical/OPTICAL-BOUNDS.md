# Common-reference bounds for optical hole Dice

For use after freezing the two reconstructions and the optical scoring rule in [the plan](OPTICAL-PLAN.md). This component reads no source data. The example is wholly synthetic.

## What the calculation answers

Can any shared set of uncertain photo labels erase the apparent advantage of one reconstruction? The lower endpoint is the smallest possible improvement and the upper endpoint is the largest. A strictly positive lower endpoint certifies a win within the specified label set. An interval crossing zero means plausible labels under the model can change the ranking. The interval quantifies sensitivity to assumptions. It has no sampling or coverage probability.

The original Helsinki camera data already share registration with the full CT proxy. Adhesive paper and perspective can confound segmentation. This audit cannot make those pictures an independent physical length standard. See [the dataset catalog](https://datakatalogi.helsinki.fi/items/855e0fe3-8898-49fc-85a2-876df8e79492/full) and [the challenge article](https://doi.org/10.3934/ammc.2023010).

## Scope and precedent

[Fernández-Barrios et al.](https://arxiv.org/abs/2611.01712) already derive sharp joint F1 bounds from labeled disagreements and uncertain agreements, including enumeration over unknown prevalence. Their §2 and equation (6) explain the fixed-prevalence weighted-sum representation and antecedents in partial identification. Here ambiguous photo boundaries may cover arbitrary agreement **and disagreement** pixels. This implementation uses order invariance of four weights and integer tests of derivative roots. The latter avoid iterating over all prevalences once pixel counts are available. No general novelty claim is needed for this audit.

## Statement

Take a common finite region of pixels. Candidate A, comparator B and true hole set Y are binary. A pixel with labels (A,B) has pattern 00, 01, 10 or 11, always in that order. Suppose L⊆Y⊆U and optionally m≤|Y|≤M. No restrictions tie together individual uncertain pixels, except for that size range. Let

- n be the four counts of all pixels,
- l be the four counts of L,
- h be the four counts of U, **including** L,
- y be the four positive counts of Y.

Feasible integer vectors satisfy l≤y≤h coordinatewise, with t=Σy in range. Every such vector is realized by choosing yᵢ−lᵢ pixels from the hᵢ−lᵢ optional pixels in each pattern. Write q=|A| and c=|B|. The score is

$$
\Delta(y)=\mathrm{Dice}(A,Y)-\mathrm{Dice}(B,Y)
=\frac{2(y_{10}+y_{11})}{q+t}
-\frac{2(y_{01}+y_{11})}{c+t}.
$$

Each empty-empty Dice equals zero by convention. The two endpoints returned by `sharp` are attained extrema of this expression, represented exactly as rational numbers. The convex hull of feasible differences need not consist entirely of feasible discrete scores.

## Proof

At t=0 both scores vanish. For t>0 the objective is linear in y, with coefficients divided by two equal to

$$
0,\quad -1/(c+t),\quad 1/(q+t),\quad 1/(q+t)-1/(c+t).
$$

The 01 pattern is always smallest and the 10 pattern always largest. The 11 coefficient has the sign of c−q. Hence a single ascending order serves every positive t. Begin at l and fill available counts in ascending order to minimize the difference for that t. An exchange from a filled higher-weight group to an unfilled lower-weight group cannot increase the objective. Repeating yields the stated greedy allocation. Reverse the order to maximize.

In either order the sequence as a function of t has at most four segments. On a segment with active pattern (a,b), the two true-positive counts equal at+k and bt+j for fixed integers k and j. Half the score difference has derivative

$$
\frac{a q-k}{(q+t)^2}-\frac{b c-j}{(c+t)^2}.
$$

After clearing positive denominators its sign is that of a quadratic. Include both clipped segment endpoints and the integer neighbours of each real root in the segment. This suffices because the difference is monotone between successive stationary points. In a constant segment either endpoint suffices. For a quadratic with positive leading coefficient and discriminant d≥0, the floor of a positive-sign solution can use ⌊√d⌋ in the numerator. The negative-sign solution uses −⌈√d⌉. Division by the positive integer denominator and taking the floor is then exact. Test each such floor and its successor. Integer arithmetic also handles a linear derivative numerator directly.

Thus after obtaining counts, only a bounded number of arithmetic operations, integer square roots and rational comparisons is needed, independent of the number of admissible prevalence values. Integer bit lengths still grow with image size. Obtaining the counts is linear in the number of pixels. Returning the realizing count vector permits an independent check of attainability. The proof covers all count ties, unavailable groups, empty predictions and presence of an optional prevalence interval.

## Geometric meaning

For a fixed optical interpretation P on an image domain, define the definitely positive core at radius r as pixels whose distance to every zero exceeds r. The possible set consists of pixels within r of a positive. Use Euclidean distances between pixel centres, including the pixel itself, then intersect both sets with the fixed scoring region. If each true pixel samples some optical pixel no farther than r, its label lies in this envelope. This follows directly by checking the labels present in the neighbourhood. Rotation by θ about a disc centre at most R pixels away moves a point by at most 2R|sin(θ/2)|. With scale s about that same centre and translation norm d, the bound rises to d+R|s−1|+2R|sin(θ/2)|. Nearest-pixel sampling can add √2/2 pixels. Use the actual inverse sampling map to set these parameters. Off-frame motion is excluded from this argument.

Unknown independent pixel choices allow much more than rigid motion. A negative lower endpoint can reflect an unrealistic deformation. For a finite family of plausible common registrations or segmentation rules, a tighter test is to call the solver on each separately and take the minimum and maximum across that family. An outer envelope over a continuous displacement budget and that finite sensitivity analysis answer distinct questions.

The code does not infer a physically valid r. Thickness effects, coating, oblique viewpoints, artifacts and modality differences can violate any chosen envelope. Report the full radius sweep and the region size. If the photo-derived region or segmentation is unreliable, leave this conclusion unresolved.

## Verification

Run the offline self-test with Python, NumPy and SciPy using the following command.

```text
python -B test_paired_dice.py
```

The tests cover all 6,188 multiset configurations through five pixels and all 32,028 feasible truth-size intervals for these configurations. A separate randomized reference explicitly enumerates sizes and sorts their rational weights in 96 larger cases. Other checks exercise an 81-digit count, strict interior minima, translations of a synthetic mask, all-positive and all-negative images, malformed masks and nesting across radii. See [the receipt](test.log).

For illustration, two artificial masks differ from a two-hole reference by shifts of one and seven pixels. The nominal paired gain is 0.11383. With three pixels of independent label uncertainty its lower bound is 0.01274. With five it falls to −0.07260. This stress example shows why reporting one score could be misleading. It tells us nothing about real scanner performance.

Computing extrema separately for each model can also erase a real guarantee. Suppose nine double-positive predictions have unknown labels, one certain positive belongs to A alone and one certain negative belongs to B alone. The shared minimum is 1/10. Subtracting separately optimized scores yields a much weaker −79/110.

## Minimal interface

```python
from paired_dice import stress

# All arrays Boolean and of the same shape. Predicted holes are positive.
for radius, ((lo, hi), sizes) in stress(A, B, optical_holes, roi).items():
    print(radius, sizes, float(lo.delta), float(hi.delta))
    print("Attaining counts", lo.positives, hi.positives)
```

For asymmetric ambiguity sets call `masks(A, B, certain, possible, roi)`. The pure Python count-level function `sharp(n, l, h, min_true=0, max_true=None)` needs no numerical dependencies. Always use one common scoring region for A and B. Repeated wedges of one object share a reference. Averaging the individual lower bounds remains conservative in that case, though it may cease to be sharp.
