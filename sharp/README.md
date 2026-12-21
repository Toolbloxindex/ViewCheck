# A stronger reconstruction closes the gap

**Stop the 1.5-point improvement claim.** The margin applied to the fixed, best-performing classical policy on seven development discs. A method that freezes uniform interiors and solves again on the remaining pixels improved mean Dice from 91.33% to 92.10%. A 512-pixel grid alone did less well. See the [complete comparison](result.json), [locked protocol](protocol.json) and [list of allowed objects](../ALLOCATION.md).

| Six-view method | Mean Dice | Wrong pixels | Wins over the discrete control | Optical gain |
|---|---:|---:|---:|---:|
| Original calibrated continuation | 91.33% | 13,922 | | |
| Discrete control on a 128 grid | 92.10% | 12,546 | | |
| Simulation-trained model with correction | 93.10% | 11,012 | 5 of 7 | +0.62 pp |
| Same model, refinement on a 256 grid | 93.37% | 10,305 | 6 of 7 | +0.85 pp |

The last row gained 1.28 points against the discrete control. Two **additional** angular samples with an earlier, conventional method yielded 95.49% and 6,650 errors on the same objects. The eight-view grid changes the directions, so this is a separate scan design. It does not show what happens when two shots are appended to a six-shot scan.

The refined model's optical advantage remains positive under a common shift of at most two pixels along each axis. A more conservative calculation that allows each uncertain pixel to vary admits a deficit of 1.47 points at radius two. The photographs were registered using the full reconstruction. These are useful independent contrasts with shared alignment. Neither proxy measures dimensions against a certified reference.

Each object contributes the mean of four angular starts. No A or C object was opened in this experiment. [Predictions](forecasts.npz) were saved and [hashed](forecast.json) before scoring. The six-view model uses the original seed 783201. Other seeds did not participate in this comparison. The [cost record](cost.json) covers 138.5 seconds on one local RTX 3070 with a highest observed temperature of 49 °C. No hosted compute was used for this study.

```sh
python -B acquire.py train held
python -B refined.py --check
```

This replays the scoring and optical comparisons from stored predictions. The initial download checks the original data archives. Prediction and scoring are separate operations. To regenerate from scratch, use a separate checkout with the pinned code, original weights, empty prediction destinations and CUDA environment described in the project notes.
