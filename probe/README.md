# Counting unavoidable errors

A four-view segmented CT can look convincing and still disagree with a measurement the model never used. How many disagreements with any compatible image can one extra angle force? A **lower** bound can invalidate a candidate. Zero is inconclusive.

## From selection to verification

We tested whether a future acquisition policy could use one of 66 new angles to disprove an otherwise compatible six-view prediction. At radii 441 and 317, five cases started compatible. With hindsight the best attainable count of new rejections was two. One fixed 105° view was just as good. An expanded model admitting both proxy references at every measured angle also gave only two. This ended the selection study. See [the decision rule](plan.lock.json) and [full counts](screen.json).

We then fixed the extra angle midway between the first two views. The primary stress test starts with 0°, 45°, 90°, 135° and validates at 22.5°. It does not update the image. An external solid disc and the four input rows alone set the response correction, center and gain. Each of the 140 measurements groups four neighboring detector samples. This is a feasibility study on the development objects from [HTC2022](https://doi.org/10.5281/zenodo.8041800), under CC BY 4.0. It is separate from the official limited-angle task.

## What the bound proves

Let p be the proposed binary void image on the 512 by 512 grid and x an unknown binary image. Let A be the integer fan projector in [check.py](../bounds/check.py) scaled by Q = 16384, y the observation in those units and m the rounded material path vector. The finite-resolution approximation, center, gain and the blank-disc calibration are part of the assumptions. Require for each row

~~~text
r = (y − Ax) / Q
‖r‖₂ ≤ R
‖r − βm‖₂ ≤ E for some |β| ≤ 1/10.
~~~

The main development bounds R = 550, E = 545 pad the previous two-reference maxima by at least 10%. They are empirical tolerances, with no external confidence level. The two masks are a segmented full-view reconstruction and the registered optical image. Their agreements with the assumptions are checked separately.

Write eᵢ = |xᵢ − pᵢ|. Since x − p = (1 − 2p)e elementwise, for any signed integer weight vector w,

~~~text
cᵢ = 10 (1 − 2pᵢ) (Aᵀw)ᵢ
T = 10 wᵀ(y − Ap)
    − min(ceil(10 Q R ‖w‖₂), ceil(10 Q E ‖w‖₂) + Q |wᵀm|)
T ≤ Σᵢ eᵢ cᵢ .
~~~

Cauchy–Schwarz bounds the two possible nuisance contributions, and both inequalities on r apply. For exactly k flips, the right side is at most the sum of the k largest positive coefficients, extended with zeros. If even that sum falls short, more than k pixels must change. We take the first index that reaches T, or zero when T is nonpositive. If no index suffices, the model is infeasible. We take the largest lower bound across the rows to avoid counting a pixel twice.

The search tests the residual, a gain-adjusted residual, clipped variants and a projected contrast. It uses floating point to find a direction. The final contrast, square-root ceilings and prefix arithmetic use integers. Compare the elementary triangle inequality and the contrast scaled by its single largest coefficient. Ordering all positive coefficients provides a smaller incremental improvement. The code checks all 36,864 binary pairs across nine tiny instances. The proof applies to the stated integer model. A failed geometry or material assumption can invalidate physical interpretations.

## Development evidence

All fixed margins are in the [locked follow-up](falsify.lock.json). Proportions below are object means of the conditional lower bound divided by observed disagreements with the full CT proxy.

| Setting | Before | With unused row | Simple triangle after | Largest coefficient after |
|---|---:|---:|---:|---:|
| Four views, learned, start 0 | 2.97% | 10.82% | 1.84% | 10.59% |
| Four views, learned, four starts | 3.59% | 14.43% | 2.26% | 14.02% |
| Four views, conventional, four starts | 2.83% | 16.71% | 2.50% | 16.25% |

At start 0, the primary four-view test narrowly met its 10% target. The lower bound increased on six of seven objects. In B04 the lower bound rose from 1,213 to 5,103 with 18,553 CT disagreements. In B01 the bound remained zero despite 1,038 disagreements. Six views plus 15° gave only 1.49% and improved two of seven. The tighter models admitted both proxies for only six or two of the seven four-view cases.

We then tried all four development starts as a sensitivity analysis. Both proxies were admissible for 28 of 28 rotations. On optical disagreements the mean fraction was 14.13% for the learned case and 16.61% for the conventional case. Higher error floors can reflect **worse** underlying images. These are seven correlated groups of views. They do not establish clinical reliability, manufacturing tolerances, or the value of an extra exposure relative to reconstruction with five views.

## Replay

~~~sh
python -B acquire.py train held
python -B probe/screen.py --check
python -B probe/falsify.py --check
python -B probe/rotations.py --check
~~~

The second script computes the selection ceiling. The [four-view cases](falsify.json) and [rotations](rotations.json) include by-row results in the order triangle, largest coefficient, final lower bound and winning contrast index (−1 where absent). All the scripts in this directory use only the B examples for numerical tests.
