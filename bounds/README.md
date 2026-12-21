# Can six measured fan views force a void to be present?

**Yes, under a specific discretized measurement model.** Consider the largest predicted opening in Helsinki development object B02. The original classical six-view forecast fixes a location to investigate. It contains 3,088 native cells. With all six views, every feasible binary image must have at least **785 void cells** inside it under the tighter residual assumptions. Under a wider model the corresponding floor is **243 cells**. Every individual row separately admits a binary image with **zero** void cells there under either model.

This addresses a practical question about ruling out a completely spurious indication. It gives a lower bound on occupied void area in the chosen region. The inferred void may be fragmented. The result cannot certify hole count, shape, diameter, material quality, detection probability or compliance with a manufacturing specification. These are through-cut acrylic phantoms. No physical deployment, industrial qualification or real metal flaw test is represented.

## Replay

The package is self-contained for checking the integer inequalities and the individual binary alternatives. Python 3.11+ with NumPy and SciPy suffices. Source replay additionally uses Pillow. Tested with Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and Pillow 13.0.0. No network, GPU, optimizer or training code is required. Run from this directory, leaving assertions enabled.

```text
python -B verify_release.py
python -B check.py
python -B test_controls.py
python -B check.py --source path/to/htc2022_teaching_data.zip path/to/htc2022_test_data.zip
python -B check_calibration.py path/to/htc2022_teaching_data.zip path/to/htc2022_test_data.zip
```

The optional ZIP files are from [Meaney et al., Helsinki Tomography Challenge 2022, v1.4.0](https://doi.org/10.5281/zenodo.8041800), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The evidence file contains derived, calibrated and quantized detector sums plus project-generated forecasts and comparisons. The original source images are excluded. The source verifier checks ZIP digests, then decodes only the solid teaching scan and the seven B full sinograms, B photographs and B segmented full-angle masks. The selected experimental inputs are six native detector rows at 0°, 30°, 60°, 90°, 120°, 150°. Source calibration separately checks the original B01 through B04 calibration schedules.

The [integer check](check.py) uses a second implementation of detector deposition. It regenerates the region from saved forecast run lengths, checks every dual multiplier, reconstructs every retained one-view alternative, and evaluates the model fit of the three saved forecasts. It checks all 28 region cases and the six B02 missed-area comparisons. For B02 the saved network forecast itself supplies a feasible joint image under both models, avoiding a vacuous guarantee even without the source ZIP. For the other objects, the source replay supplies an explicit feasible reference. Without the ZIP, CT and optical flags are stored metadata. The [recorded source replay](source.log) recomputes them. The file manifest detects accidental changes and is unsigned.

## The paired numerical example

The forecast arrays use threshold 128 on the original unsigned 8-bit 128×128 outputs. This test takes the first start only. Repeat each cell into its native 4×4 block. Select the largest 8-connected classic component, breaking size ties in raster discovery order. The alternative scoring region is its Euclidean eight-pixel halo, including the region itself. No CT or photo reference selects the region. All B02 area quantities below are in native square pixels. Decimal lower bounds are displayed to four places. The machine-checkable numerators are authoritative.

| B02 region | Cells | Lower at 197 | Lower at 317 | CT proxy | Optical |
|---|---:|---:|---:|---:|---:|
| Component | 3,088 | 784.7539 | 242.8813 | 3,088 | 3,086 |
| Component and halo | 5,090 | 1,527.3609 | 905.2587 | 3,974 | 3,939 |

The first result is exactly 4,213,115,592,211 divided by 5,368,709,120. Integer occupancy rounds this lower bound upward. A second question asks how much void area is necessarily **missed** by each reconstruction over the full frame. Using the complement of each predicted aperture mask as the target region gives the following results with the same split dual search.

| B02 forecast | Lower at 197 | Lower at 317 | Missed CT cells | Missed optical cells |
|---|---:|---:|---:|---:|
| Classical binary | 3,524.5577 | 2,142.8818 | 5,463 | 5,393 |
| Gain-calibrated binary | 84.0717 | 0 | 1,761 | 1,749 |
| Local network | 0 | 0 | 903 | 923 |

The calibrated and network forecasts are themselves feasible at 317. The network also fits at 197. A correct universal lower bound on their missing area must equal zero whenever the forecast fits, since one admissible image then has no misses. In particular a zero floor does not validate the reconstruction. A separately optimized drift-only multiplier obtained 3,532.10 for the original classical missed area at 197. The table uses the same search protocol for each forecast. None of the positive dual values is claimed to be sharp.

The classical and gain-calibrated controls used the 6-binary2 output of two development runs. The learned control used 6-plus. [Run hashes and observed discrepancies](control.log) identify the original archives. The compressed run lengths in [evidence.json](evidence.json) are sufficient to recover all binary predictions used here. Prediction generation and model training cannot be reproduced from these masks alone.

## Full development panel and adverse checks

All results below are exploratory. First four B cases provided calibration. The last three had already contributed optical checks and calibration trends were known. The fixed contrast model was developed after seeing early B results. B02 was selected to illustrate a successful, independently checkable case. No confirmation objects were opened in this review.

| B level | Core area | Lower at 197 | Lower at 317 | Empty individual rows at 197 / 317 | Photo fits at 197 / 317 |
|---|---:|---:|---:|---|---|
| 1 | 3,600 | 424.34 | 0 | 6 / 6 | no / yes |
| 2 | 3,088 | 784.75 | 242.88 | 6 / 6 | yes / yes |
| 3 | 6,912 | 1,534.35 | 900.17 | 5 / 5 | no / yes |
| 4 | 14,816 | 4,849.35 | 3,877.17 | 0 / 1 | no / yes |
| 5 | 2,960 | 246.67 | 0 | 6 / 6 | no / yes |
| 6 | 20,848 | 5,864.03 | 4,698.96 | 3 / 3 | no / yes |
| 7 | 12,816 | 3,274.95 | 2,398.72 | 3 / 4 | no / no |

Every CT proxy fits both models. Only one of seven optical masks fits at 197. Six fit at 317. B07 fails both. These are independent contrast checks with shared alignment. The [dataset catalog](https://datakatalogi.helsinki.fi/items/855e0fe3-8898-49fc-85a2-876df8e79492/full) and [challenge paper](https://doi.org/10.3934/ammc.2023010) document manual optical alignment to the CT proxy and adhesive texture. Photo masks retain bright, neutral-seeded interior components. A failed photographic fit precludes using that mask as an admissible image. Neither successful comparison certifies that a real part falls inside an error set.

The individual-row control constructs alternatives using only binary cells within 210 pixels of the image center and outside the named region. It uses cells whose projected weight lies in only one detector group and selects a stored prefix of those cells per group in raster order. All six assignments need not coincide. They may describe implausibly irregular holes. This explicitly tests what can be inferred without a smoothness, minimum-feature or connectivity prior. Fewer than six successes indicate an incomplete construction. A failed search is not proof of single-row sufficiency.

## Scope of the numerical guarantee

See [the formulation and proof](DUAL.md). The error models use 1.10 times empirical development maxima with upward rounding. The [calibration replay](calibration.log) shows the three resulting radii. They provide no probabilistic coverage or guarantee of transfer across instruments, parts or materials. The proof applies to a finite pixel model with a specified gain rule, an integer-weight fan approximation and bounded residuals. The inference can fail with unmodeled scatter, beam hardening, miscentering, registration mismatch, depth variation or discretization. The radius is a joint condition on a whole detector row in pixel-area units. It is not a bound on each physical flaw's diameter.

Use the positive result as an audit of whether stated assumptions and measured views force a minimum area in a selected region. The main limitation is calibration credibility. Qualifying such bounds for practical inspections would require independent reference parts and a validated measurement model.
