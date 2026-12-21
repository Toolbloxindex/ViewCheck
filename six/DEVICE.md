# Sensitivity to initialization

The primary result uses the original seed 783201 and the network after training step 2,048. A second, preassigned seed 290143 tested whether the outcome depended on initialization. Both models completed the same training on the same local RTX 3070. A separate attempt at a different training device did not return a finished artifact within its resource limits. **Training portability remains unverified.** No result from another device contributed to the scores.

| Protocol | Dice vs full CT | Wins vs classical | Dice vs photo | Wins vs classical |
|---|---:|---:|---:|---:|
| Calibrated discrete continuation | 91.326% | — | 89.915% | — |
| Primary | 93.099% | 7/7 | 91.187% | 6/7 |
| Second seed | 93.329% | 7/7 | 91.386% | 6/7 |

The seven development objects were used to refine the model and measurement correction. The four angular origins on each disc are correlated. The photographic masks have independent contrast but share registration with the CT reference. The direction of the mean advantage can change if uncertain edge pixels can each move within two pixels. See [the optical bounds](../optical/OPTICAL-BOUNDS.md) and [the measured feasibility bounds](../bounds/README.md).

From the repository root, recompute scores for the two saved models after acquiring both source archives.

```sh
python -B six.py --check
python -B photo.py local --check
python -B six.py --role replica --check
python -B photo.py replica --check
```

With a compatible GPU add a separate `python -B six.py --role replica --rerun` for fresh predictions. The same call accepts `--cpu`. Replace `replica` with `local` for the primary seed. To train into an empty output folder use `python -B fit_six.py fresh replica` or `python -B fit_six.py fresh2 local`. Check the source hashes, seed and initialization protocol before comparing scores. An identical artifact digest is not guaranteed across hardware.
