# Fan geometry and optical checks for native-view selection

This folder contains a fixed-view rival, a separate optical-contrast check and replay tools. It has no images, trained weights, captured projections or model predictions. The only HTC test records used during development were seven B photographs and their seven matching segmented full-data proxies. All A and C records remain unexamined by this reviewer. Results here do not establish that a learned policy improves reconstructions.

## Fast path

Run from this directory. The tested environment used Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and Pillow 13.0.0. The scripts need no network. Use the original local ZIP files from [Meaney et al., Helsinki Tomography Challenge 2022](https://doi.org/10.5281/zenodo.8041800), licensed CC BY 4.0. Replace the illustrative paths below with their locations.

```text
python -B verify_release.py
python -B check_fan.py
python -B test_fan.py
python -B test_paired_dice.py
python -B test_photo.py
python -B check_teaching.py path/to/htc2022_teaching_data.zip
python -B replay.py path/to/htc2022_test_data.zip --group B
```

The B replay loads only the seven named B photo and segmented FBP pairs. It requires the seven pre-comparison optical digests and the development diagnostics to reproduce. No composite images are opened. The teaching replay uses only the segmented TA record. The original freeze digest file includes the locally retained B mask stack. That binary is excluded here. The B replay instead verifies every individual row-major uint8 mask hash in [the freeze log](B-photos.log). The digest manifest protects against accidental byte changes only. It is not a signature.

## Scoring four starts

Use one frozen candidate and one frozen comparator. Both input arrays must be Boolean hole masks of shape (4,128,128), with true for holes, in canonical start order 0°,45°,90°,135°. Supply the original RGB photo PNG bytes. If already decoded, supply an unsigned 8-bit RGB array of shape (512,512,3) as the keyword argument rgb. An explicitly precomputed optical mask can instead be supplied with the keyword photo_holes. That mode cannot verify the extraction diagnostics.

```python
from photo_test import paired_photo
result = paired_photo(candidate, baseline, photo_bytes)
print(result["mean_delta"])
print(result["uncertainty"]["3"]["mean_lower"])
print(result["common_translation"]["minimum"])
print(result["photo"]["flags"])
```

For CLI use, each two-array NPZ must contain exactly candidate and baseline, with the shape and polarity above. For group mode use the original file stem before the photo suffix, for example htc2022_01b.npz. The group tool reads and validates every prediction pair before any photos. Freeze all model outputs, hashes, policies and thresholds independently before opening confirmation images. This script cannot establish when someone created the inputs.

```text
python -B photo_test.py pair.npz photo.png
python -B replay.py path/to/htc2022_test_data.zip --group B --predictions path/to/b-pairs
```

Only for later authorized confirmation, change the group to H and supply a directory containing all 14 fixed A and C prediction pairs. That mode reads only the corresponding photographs by default. The separate flag --include-held-ct adds the corresponding segmented CT proxies. Neither confirmation path has been exercised on H in this review. A missing required object aborts the group replay. Flags and unexpected photos must be retained and reported. Never drop failed cases to improve a result.

### Coordinate convention

Rows increase downward. For an original-frame pixel use X=column−255.5, Y=row−255.5. To sample the canonical mask at start angle a, form x=X cos(a)−Y sin(a), y=X sin(a)+Y cos(a). The canonical cell column is floor((x+256)/4), row floor((y+256)/4). This is nearest-cell sampling with exact halfway ties assigned the higher index. Out-of-array samples are false and all scoring locations lie inside every canonical array. No learned output is aligned to any photo or CT truth.

For the asymmetric original coordinate (350,215) in column-row order, the four rounded canonical locations are (350,215), (351,294), (296,350), (217,351). [The synthetic test](test_photo.py) checks this and the converse mapping. On teaching TA, passing canonical reference masks back through this scorer gives Dice 0.9701 to 0.9711 relative to the original full-resolution mask in R. This is a grid-conversion check. It measures the effect of this particular thresholding and resampling pipeline. It does not impose a theoretical ceiling on predictions.

### Interpreting the numbers

The fixed region R is the 210-pixel radius circle about (255.5,255.5) on the original 512×512 grid. [The optical rule](OPTICAL-REPAIR.md) keeps bright openings with a neutral core, excludes components touching the frame and uses no proxy to register or threshold the image. Small or dark openings may be missed. Report the interior-hole metric as such. A flag signals extraction risk. The frame, outer rim and off-frame labels are outside the claim.

* mean_delta is the arithmetic mean of four paired differences in hole Dice, candidate minus baseline. Use the physical object as the analysis unit. Report ties, failures and the distribution across objects.
* uncertainty gives exact per-start extrema over every assignment of uncertain pixels for each radius. The mean of their lower bounds is a conservative lower bound for four starts sharing one unknown reference. It can be pessimistic because the individual worst assignments may conflict. Sizes are certain, nominal, possible and scoring-region pixel counts. See [the proof](OPTICAL-BOUNDS.md).
* common_translation takes each of the 25 whole-pixel displacements in the square [−2,2]², applies one displacement to the photo for both methods and all starts, computes the mean for that object, then reports its minimum and maximum. This finite set was chosen after seeing B registration diagnostics. It has no guarantee for continuous shifts, rotations or distortion. Radius 3 covers all 25 translations. The scoring region is well inside the frame.
* paired_summary averages at equal physical-object weight. Worst common shifts may differ from one object to another. This is a sensitivity analysis, with no sampling-confidence interpretation.

## Development evidence

The [initial precommitment](OPTICAL-DEV.md) preceded all image inspection. The first rule detected 78 components in the first B photo although only four large openings were visible. A [revised rule](OPTICAL-REPAIR.md) was developed from the seven photographs alone before comparison to any matching segmented CT image. [The original logs](A-photos.log), [the revised logs](B-photos.log) and [the paired table](B-optical-comparison.csv) are preserved.

| Level B | Interior optical pixels | Interior CT pixels | Hole Dice | Diagnostic shift in rows, columns |
|---|---:|---:|---:|---:|
| 1 | 13,787 | 13,636 | 0.9644 | −1, +1 |
| 2 | 21,808 | 21,896 | 0.9821 | 0, +1 |
| 3 | 51,710 | 53,013 | 0.9736 | 0, −1 |
| 4 | 72,178 | 73,435 | 0.9820 | 0, 0 |
| 5 | 26,096 | 26,836 | 0.9646 | 0, +2 |
| 6 | 44,591 | 45,624 | 0.9686 | +1, +1 |
| 7 | 50,314 | 52,013 | 0.9577 | +1, +2 |

All seven matched the identity orientation over the eight square symmetries. The strongest alternate orientation attained 0.6691. The mean unshifted score improved from 0.94890 for the initial extraction to 0.97044 for the revised method. The revised minimum of 0.95771 and mean exceed the precommitted 0.85 and 0.93 gates. The diagnostic shifts above were measured over a ±5-pixel grid. They are never applied to the nominal score. A radius-3 envelope missed 72 CT-positive pixels on B7 and contained the other six references in R. Radius 5 contained all seven B references in R. Neither observation establishes coverage on unseen objects.

These are two correlated contrasts. The [Helsinki catalog](https://datakatalogi.helsinki.fi/items/855e0fe3-8898-49fc-85a2-876df8e79492/full) and [competition paper](https://doi.org/10.3934/ammc.2023010) explain that photos were aligned to the segmented full-angle FBP proxy. The camera images do not certify manufacturing dimensions, hidden geometry or physical truth at a given depth. The tactile appearance of the adhesive also differs from the X-ray contrast.

## Strong coverage comparator

Use the native physical rows in [fan-gaps.csv](fan-gaps.csv) for the corresponding measured wedge and added budget. [The proof and scope](FAN-GAPS.md) describe the nominal centered-disk minimax criterion, including all physical half-turn choices. The optimal geometric design is not assured to be the best reconstruction design. A separately optimized static schedule on developmental data remains a useful additional rival.
