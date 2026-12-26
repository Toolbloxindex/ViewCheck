# ViewCheck

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Live Interactive Viewer](https://img.shields.io/badge/Viewer-Live%20GitHub%20Pages-2b5c8f.svg)](https://toolbloxindex.github.io/ViewCheck/)
[![Research Note PDF](https://img.shields.io/badge/Note-ViewCheck.pdf-4a4a4a.svg)](note/ViewCheck.pdf)

**How much of a sparse-view CT reconstruction can a single unused X-ray angle rigorously disprove?** ViewCheck evaluates a deterministic integer lower bound on the minimum number of pixels that must change in a four-view reconstruction when audited against a withheld fifth projection, tested across 14 unseen drilled plastic discs from the Helsinki Tomography Challenge 2022 (HTC2022). Although the fifth view raises the equal-weight mean neural lower bound from 3.22% to 11.31% of full-CT disagreements, the overall verdict is an explicit **stop for use as a reliability check** because the independent optical reference check failed on discs 01A and 05A.

[**Open live interactive viewer**](https://toolbloxindex.github.io/ViewCheck/) · [Download offline HTML](https://raw.githubusercontent.com/Toolbloxindex/ViewCheck/main/ViewCheck.html) · [Read the six-page research note (PDF)](note/ViewCheck.pdf) · [Reproduce the results](REPRODUCE.md)

## Try it in a minute

Open the [live interactive viewer](https://toolbloxindex.github.io/ViewCheck/) (or save `ViewCheck.html` and open it locally with zero network requests). All 14 reserved discs, both reconstructions (neural and conventional binary TV), four starting orientations, and both reference masks are embedded in the file.

1. Start at **04A, 0°**. The four input views force **0** pixel changes. Auditing the same four-view image against the unused `22.5°` view forces at least **7,074** pixel changes under the integer error model (out of **24,428** disagreements with the full-CT proxy).
2. Drag the additive tolerance slider (`Δ = 0` to `300`) to see which integer counts survive as the Euclidean residual limits relax (`7,074` down to `4,950` pixels).
3. Switch to **01A** and **05A, 90°** to inspect the two reference-check failures that triggered the Stop verdict.

## Verdict and confirmation summary

**Stop for use as a reliability check.** Adding the fifth angle exposed substantially more error on harder discs, but the fixed error model (`R = 550`, `E = 545`) and the frozen optical extraction failed a prespecified physical validation requirement. These are retrospective measurements of drilled acrylic discs; nothing here establishes a safety guarantee or supports a clinical or manufacturing decision.

| Equal-weight metric across 14 unseen A and C discs (56 orientations) | Neural | Conventional |
| --- | ---: | ---: |
| Lower bound / CT disagreements, four views (before) | 3.22% | 3.13% |
| Same four-view image, audited with fifth view (after) | **11.31%** | **14.09%** |
| Fifth-view increase (percentage points) [95% paired object CI] | +8.09 [3.63, 13.40] | +10.97 [7.02, 14.60] |
| Validated bound: simple triangle inequality / largest-coefficient scaling | 1.69% / 10.92% | 2.13% / 13.67% |
| Four-view hole Dice against full-CT proxy | 82.81% | 80.23% |
| Five-view hole Dice after reconstructing with all five views | 88.18% | 86.16% |
| Reference mask admission (all 5 angles, no optical flags) | 56/56 CT, 53/56 photo (Stop) | 56/56 CT, 53/56 photo (Stop) |

Key caveats and failure findings:

* **Optical extraction failure (01A) and tolerance exceedance (05A):** Full-CT reference masks satisfied the detector bounds in **56 of 56** cases, whereas registered photographic masks passed only **53 of 56**. On **01A**, bright surface mottling merged interior regions to the rim under the frozen threshold (`177`), producing an empty mask (`0` pixels) with three quality flags (`empty`, `bright rim`, `exterior reaches ROI`). On **05A** at the `90°` start, an unflagged optical mask produced residual norms `650.65` and `647.98` on the `22.5°` view, exceeding `R = 550` and `E = 545`.
* **Exploratory sensitivity rerun did not rescue the verdict:** Enforcing a minimum optical threshold of `205` and widening both tolerances by `200` to `(750, 745)` admitted all 56 alternative masks ([`witness/sensitivity.json`](witness/sensitivity.json)), but mean validated fractions fell to **8.11%** (CT) and **7.96%** (photographs), below the prespecified **10%** and **8%** targets.
* **Scope of the theorem:** Both references can be imperfect and share physical disc registration. The integer certificate is conditional on the stated discrete fan-beam model, counts unavoidable flips without localizing them, and gives no exculpatory assurance when zero (levels 01 and 02 returned zero bounds despite 426 to 3,274 mean CT disagreements).

## Quickstart and offline verification

All 560 stored view bounds (235 strictly positive) can be rechecked offline without loading reference masks, training code, or external archives:

```sh
python3 -B witness/verify.py
node presentation/proof_test.cjs
node presentation/state_test.cjs
```

* `witness/verify.py` (NumPy and standard library only) reconstructs each integer fan-beam projection, evaluates signed detector contrasts, and checks every lower bound in integer arithmetic.
* `presentation/proof_test.cjs` and `presentation/state_test.cjs` (Node.js built-ins only) independently verify all 560 bounds, 448 mask and Dice comparisons, and 13 tolerance steps directly against the embedded `ViewCheck.html` bundle.
* For complete CPU replay from the SHA-256-pinned HTC2022 v1.4.0 archives, see [`REPRODUCE.md`](REPRODUCE.md).
* For the locked allocation, protocol, integer proof, and development history, see [`ALLOCATION.md`](ALLOCATION.md), [`witness/PROTOCOL.md`](witness/PROTOCOL.md), [`probe/README.md`](probe/README.md), [`witness/scores.json`](witness/scores.json), [`DEVELOPMENT.md`](DEVELOPMENT.md), [`six/DEVICE.md`](six/DEVICE.md), [`sharp/README.md`](sharp/README.md), and [`bounds/README.md`](bounds/README.md).

## Attribution and transparency

The underlying scan measurements and reference images come from [Alexander Meaney, Fernando Silva de Moura, Markus Juvonen, and Samuli Siltanen, *Helsinki Tomography Challenge 2022 (HTC2022) open tomographic dataset, v1.4.0*](https://doi.org/10.5281/zenodo.8041800) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original archives are fetched separately and SHA-256 verified; derived masks and pooled projections in this repository are modified as documented in [`REPRODUCE.md`](REPRODUCE.md). The source authors have not reviewed or endorsed these experiments.

Limited-angle reconstruction, binary tomography quality bounds, and adaptive view selection have an established literature; see the [HTC2022 challenge paper](https://doi.org/10.3934/ammc.2023010), [binary tomography bounds](https://doi.org/10.1016/j.dam.2012.11.010), [dynamic angle selection](https://doi.org/10.3934/ammc.2025010), and [task-adaptive angle selection](https://doi.org/10.3390/jimaging10090208). No priority claim is made.

*Research and AI-assistance note:* This repository is an independent undergraduate research project conducted at TU Delft with AI-assisted coding, exposition, and adversarial auditing. Every reported bound can be verified offline with the commands above; independent human specialist peer review remains pending.
