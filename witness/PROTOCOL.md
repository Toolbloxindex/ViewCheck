# Protocol for the reserved discs

Does a fixed unused angle give an operator a meaningful conditional lower bound on mistakes in a plausible four-view reconstruction? We test this on the 14 reserved A and C discs of [HTC2022](https://doi.org/10.5281/zenodo.8041800), under CC BY 4.0. All seven B objects were used in development. [Allocation](../ALLOCATION.md) predates the test archive download. We use only the solid disc for calibration. No additional learning. No official leaderboard claim.

## Sequence

1. Hash the code, parameter files, primary checkpoint and this protocol. Lock the decision referencing that manifest. Rehearse on B. No image, scan data or reference for A or C may be opened before these locks.
2. Process all fourteen A and C objects, each at starts 0°, 45°, 90° and 135°. Use exactly the relative angles 0°, 45°, 90° and 135°. Estimate center and gain from each such quartet and the solid disc. Convert each 128 by 128 forecast to internal voids at threshold 128 after uint8 rounding. Expand by four in both axes. Preserve the trained 783201 checkpoint with 28 final box iterations as primary. Include the calibrated conventional TV and binary continuation at penalty 0.0012. Authoritative inference uses single-threaded CPU for reproducibility. The models are independent across orientations, which share many measurements and one object.
3. Save and hash every four-view prediction. Only then take the relative 22.5° measurements for validation. No orientation uses these in step 2. Compare the maximum per-view conditional bound before and after the fifth measurement using the original calibration. Additionally reconstruct using all five inputs with the same model and same conventional settings for context. Recalibrate only those five-input reconstructions. Record their hashes, derived integer measurements and signed contrasts. No reference images may be inspected until both prediction stages and evidence are locked.
4. Open all reference masks, compute the metrics and save the complete record. Average four starts within each object, then weight all fourteen objects equally. No replacement, checkpoint selection or masking of failures. Check both measured reference predictions for zero lower bound when feasible. Publish all angles and both references.

## Measurement model

The [development proof](../probe/README.md) applies unchanged to the integer fan projector at scale 16,384. Fix R = 550, E = 545. Each view must meet both Euclidean constraints. The true binary void image is unknown. A claim about it is conditional on both constraints, the center and gain estimates, the approximation and discretization. The lower bound is the maximum over single views. Sum of separate view counts could double-count a pixel and is never used. Compare the elementary triangle bound, largest coefficient scaling, and the bound from ordering coefficients. A zero value has no exculpatory force. The references are imperfect and share registration.

For the first proxy, fill holes of the provided full-scan FBP segmentation and subtract the original material. For the other, apply the existing white-component detector in the registered photograph. Use bilinear interpolation and threshold at 0.5 on the native grid for nonzero starts, with no registration optimization. Preserve any quality flags.

## Decision fixed before numerical access

A full test needs both references at all four starts of every object. An unavailable or malformed source is inconclusive with missing cases reported. Flagged optical extraction or disagreement with the model counts against the main decision. No tolerance is fitted on the reserved objects.

For a proposed four-view image and reference r define the fraction as the integer error floor divided by max(1, count of disagreeing pixels). Average fractions within each object. Report equal-object means, 20,000 paired object resamples with seed 920381, percentile intervals and all leave-one-object omissions. Report identical summaries by difficulty level and using one resampling unit per level as a dependence sensitivity. They do not validate physical truth.

The primary four-view neural test must clear **every** condition.

* Both reference masks satisfy the model at all five angles of all starts without optical flags. No lower bound exceeds the number of disagreements for any admissible proxy. Any invalid integer proof stops the method.
* With validation, average at least 10% of CT disagreements and 8% of optical disagreements. At least eight of fourteen objects have a strictly higher average fraction using the extra row than using the original four for the CT proxy.
* Mean increase in the CT fraction at least five percentage points, with positive lower 2.5% paired object bootstrap limit. The validated mean must beat the simple triangle bound by at least five points. Report the difference from maximum-coefficient scaling without attaching a superiority claim.

Repeat the same rules as a descriptive control for the conventional prediction. Also report raw counts and five-view reconstruction accuracy. No alternative method can rescue the primary decision. No claim about medical applications, exposure reduction, superiority of learning or absolute physical accuracy. The specific question concerns evidence against a four-view image, even if an operator could recompute the image using the extra angle.
