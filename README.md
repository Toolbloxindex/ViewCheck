# ViewCheck

**How much of a CT reconstruction can a single unused X-ray angle disprove?**

A neural network predicts the holes in a plastic disc from four measured directions. A fifth direction tests that prediction without seeing the answer. If the proposed image leaves too much detector signal unexplained, we can count a minimum number of pixels that would have to change under an explicit error model.

[Download the interactive viewer](https://raw.githubusercontent.com/Toolbloxindex/ViewCheck/main/ViewCheck.html) · [Read the five-page study](note/ViewCheck.pdf) · [Verify the result](REPRODUCE.md)

Save `ViewCheck.html` and open it locally in a modern browser. All 14 discs, both reconstructions, four starts and two references are built in. There are no external scripts or network requests. Start at **04A, 0°**. The first four directions force zero changes. With the extra direction, at least **7,074** pixels have to change under the model. The CT reference differs at 24,428 pixels. Adjust the error tolerance to see which counts survive. Then try **01A** and **05A, 90°** to see why the trial failed.

## The verdict

**Stop for use as a reliability check.** The extra view exposed more errors, but the fixed error model and the optical check failed a required test. These are retrospective measurements of drilled discs. Nothing here establishes a safety guarantee or supports a clinical decision.

| Equal-weight result on 14 unseen parts | Neural | Conventional |
| --- | ---: | ---: |
| Lower bound as a share of CT disagreements, four views | 3.22% | 3.13% |
| Same four-view image, checked against a fifth view | **11.31%** | **14.09%** |
| Four-view hole Dice against the CT proxy | 82.81% | 80.23% |
| Hole Dice after reconstructing with all five | 88.18% | 86.16% |

The neural share increased by 8.09 percentage points, with a paired 95% resampling interval of 3.63 to 13.40 points. Ten parts improved. A simpler coefficient bound reached 10.92%. The four starts on each part are correlated. The uncertainty calculation resamples parts and repeats the analysis by difficulty level.

* The CT-derived mask met the detector constraints in 56 of 56 cases. The photographic mask met them in 53 of 56. The optical extraction missed every hole on 01A. The 05A photograph also exceeded the limits in one orientation.
* An [exploratory rerun](witness/sensitivity.json) changed the optical threshold and relaxed the constraints. All reference masks then passed, but the mean fractions fell to 8.11% for CT and 7.96% for photographs, below the original requirements of 10% and 8%.
* Both references can be wrong and share registration. The theorem is conditional on the measurement model. It gives a count without locating the errors. A zero lower bound provides no assurance.

## How to inspect it

1. Read the [allocation](ALLOCATION.md) and [locked protocol](witness/PROTOCOL.md). Seven B discs were used in development. All A and C discs were reserved. Predicted masks and signed detector contrasts were committed before opening their reference images.
2. Follow the [integer argument](probe/README.md) or run `python -B witness/verify.py` with NumPy. It checks all 560 individual bounds from stored measurements and predictions without loading labels. The viewer has a separate [JavaScript implementation](presentation/proof.js).
3. Inspect the [scores](witness/scores.json), [sensitivity code](witness/sensitivity.py) and [complete replay](REPRODUCE.md). The earlier [teaching pilot](DEVELOPMENT.md), [two training seeds](six/DEVICE.md), [stronger classical baseline](sharp/README.md) and [regional bounds](bounds/README.md) document how the question changed.

## Credit and scope

The data source is [Alexander Meaney, Fernando Silva de Moura, Markus Juvonen and Samuli Siltanen, Helsinki Tomography Challenge 2022 (HTC2022) open tomographic dataset, v1.4.0](https://doi.org/10.5281/zenodo.8041800), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original archives are fetched separately and verified. Included derived images are modified. Changes include native angular selection, thickness calibration, orientation, spatial pooling, void extraction, segmentation and conversion to 8-bit values. Source authors have not reviewed or endorsed these experiments.

Limited-angle reconstruction, learned acquisition and defect-oriented choices already have a substantial literature. See [the challenge](https://doi.org/10.3934/ammc.2023010), [active learning for acquisition](https://doi.org/10.3934/ammc.2025010) and [task-specific view selection](https://www.mdpi.com/2313-433X/10/9/208). No priority claim is made.
