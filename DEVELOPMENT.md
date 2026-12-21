# ViewCheck teaching pilot

What can four additional X-rays recover after a scanner acquired a short arc?

The experiment uses genuine fan-beam measurements of drilled plastic discs. A compact network learns to locate internal holes from synthetic examples. At prediction time it sees selected detector rows and the response of a separate solid calibration disc. Reconstruction targets, photographs and the rest of the scan are withheld from the model.

## Teaching pilot

| How the 35 views are spent | Internal hole Dice |
| --- | ---: |
| 31 consecutive degrees then 4 adjacent positions, learned | 87.67% |
| Same start then 60°, 90°, 120°, 150° from the first source, learned | **92.84%** |
| Same dispersed measurements, 32 SIRT steps | 83.06% |
| Same learned model, dispersed measurements reversed at inference | 80.00% |
| All 35 views freely distributed across a half turn, filtered backprojection | **98.11%** |

The initial arc runs from 0 to 30° in 1° steps. We score each teaching object at four starts, then average the four objects equally. The reference is a thresholded reconstruction of the complete scan. This development test passed its predeclared gate. One object favored SIRT over the network. The last row is a stronger acquisition when the operator can start from scratch. The potential application here is a **supplement to data already taken**, provided the other positions are accessible.

This pilot is retrospective. The input archive has already undergone detector corrections. Counts are physical source positions used for inference. They do not measure exposure, movement time or money saved. The reference may be wrong. This work has no demonstrated safety, medical or inspection use.

## Reproduce the first result

Use Python 3.12 with NumPy, SciPy, Requests, psutil and PyTorch. The recorded versions are in [environment.md](environment.md). In a clean environment with those dependencies, run

```sh
python -B acquire.py train
python -B geometry_check.py
python -B train.py --check --cpu
```

The check verifies the source lock and the saved weights, repeats the entire teaching evaluation and compares every per-object score within 0.001. The recorded CPU and GPU paths agree to five displayed decimal places on this system. Weights are a NumPy archive loaded without pickle. For a new training run, use a fresh directory, copy the six root Python files and only `pilot/plan.lock.json`, then run the first two commands above and `python -B train.py` on a supported NVIDIA GPU. GPU arithmetic may differ across systems.

The [protocol](pilot/protocol.json) and [initialization note](pilot/STARTUP.md) preserve the pilot history. [Allocation](ALLOCATION.md) fixes the development and confirmation groups in the separate challenge archive. These are our acquisition experiments, separate from the official HTC contest and scoring.

## Credit and scope

The data source is [Alexander Meaney, Fernando Silva de Moura, Markus Juvonen and Samuli Siltanen, Helsinki Tomography Challenge 2022 (HTC2022) open tomographic dataset, v1.4.0](https://doi.org/10.5281/zenodo.8041800), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original archives are fetched separately and verified. Included derived images are modified. Changes include native angular selection, thickness calibration, orientation, spatial pooling, void extraction, segmentation and conversion to 8-bit values. Source authors have not reviewed or endorsed these experiments.

Limited-angle reconstruction, learned acquisition and defect-oriented choices already have a substantial literature. See [the challenge](https://doi.org/10.3934/ammc.2023010), [active learning for acquisition](https://doi.org/10.3934/ammc.2025010) and [task-specific view selection](https://www.mdpi.com/2313-433X/10/9/208). No priority claim is made.
