# Reproducing ViewCheck

Run the following from the repository root with Python assertions enabled. Use a fresh environment. The authoritative results used single-threaded CPU inference with an already trained checkpoint. No GPU, account or secrets are needed for verification.

## One-minute check without the source archives

```sh
python -m pip install numpy==2.5.5
python -B witness/verify.py
```

This small checker reconstructs each integer projection, evaluates the signed contrast and checks the pixel count using integer arithmetic. Expect 560 bounds, 235 strictly positive. It uses no reference image or training code. This verifies the inequalities for the stored inputs. Reconstructing those inputs from the scanner records is a separate check.

For a second implementation run these with Node.js. The tests use built-in modules only. The recorded version is 22.17.1.

```sh
node presentation/proof_test.cjs
node presentation/state_test.cjs
```

The first compares the embedded data to the saved answers for all 560 bounds and 448 mask comparisons. The second runs the controls against a simulated document. It checks state transitions, canvas pixel data and tolerance changes. Browser layout and rendering are outside its scope.

## Full CPU replay on the real measurements

Use Python 3.12 and the packages in [environment.md](environment.md). Set the OpenMP, MKL and OpenBLAS thread counts to one before starting. Use the same versions for byte comparisons. A different CPU, wheel build, platform or math library can change rounding near a threshold. Check any differences before drawing conclusions.

```sh
python -B acquire.py train held
python -B witness/guard.py --check
python -B witness/predict.py four --check
python -B witness/predict.py five --check
python -B witness/proof.py --check
python -B witness/verify.py
python -B witness/score.py --check
python -B witness/sensitivity.py --check
python -B presentation/make.py --check
```

The first command retrieves two [HTC2022 v1.4.0 archives](https://doi.org/10.5281/zenodo.8041800) into `cache/` or verifies the existing copies. Total size is 123,681,956 bytes. The detector measurements and reference images remain inside the original ZIPs. Expected SHA-256 digests are shown below.

| Archive | SHA-256 |
| --- | --- |
| htc2022_teaching_data.zip | `0b7aa2a252ff63d07a9aa3d9f9af218a57f0da1f4bb8fb5e00e6c6595ce18472` |
| htc2022_test_data.zip | `8a19e3ef853a96d21bdf411e4846012218a7258bc5260fc8cf5aa908f395f9bf` |

The commands verify the code manifest, repeat the four- and five-view predictions, reconstruct the integer evidence, check all inequalities, score all reserved parts, replay the exploratory analysis and rebuild the offline viewer in memory. The initial CPU runs for the two predictions and evidence took about 65, 79 and 30 seconds. The source protocol and both predictions are immutable. Use a separate copy for modifications.

For the optional paper build, use the same release of Matplotlib for its bundled typefaces.

```sh
python -m pip install matplotlib==3.11.2 reportlab==4.4.10 pypdf==6.5.0
python -B note/build.py --check
```

## Audit trail

* [Allocation](ALLOCATION.md) was set before the challenge archive download. A and C were never used in development. [The protocol and sources](https://github.com/Toolbloxindex/ViewCheck/tree/2ff16451b1c0f2541da2a0299cede42d4a31b1f1/witness) were frozen before opening the reserved objects.
* The standalone source list missed a transitive import. The helper [bounds/optical_a.py](bounds/optical_a.py) supplies the optical region, luminance and threshold operations. It was present unchanged in the frozen commit and the predictions commit. Its SHA-256 is `76eec1b47110c897cbbddfa2dc6ccb8e0bcdf9cab7cf0fb5d12f1579b14ea84e`. Run the additional check below. The original source list is preserved.
* [The predictions and detector evidence](https://github.com/Toolbloxindex/ViewCheck/tree/b3c6d9f1186811229e3765a0ac89ded690defed6/witness) were stored before opening the CT reference masks and photographs. [Scores](witness/scores.json) have SHA-256 `afa4d81e5c263d114bed782c72539a6de364499bbb5e41e73cfb35e02aa02268`. The [sensitivity analysis](witness/sensitivity.py) came after scoring. It cannot change the verdict.
* The neural checkpoint comes from [the earlier study](six/NEURAL.md). Local training on a single RTX 3070 took 259 seconds for the primary seed and 221 seconds for the second seed. Four earlier T4 allocations produced no usable remote checkpoint. Allocation duration at the displayed rate totals about 0.46 nominal Colab units. Metered charges can post later. The confirmation required zero Colab units. No cross-device training claim is made.

```sh
python -c "from hashlib import sha256; from pathlib import Path; assert sha256(Path('bounds/optical_a.py').read_bytes()).hexdigest() == '76eec1b47110c897cbbddfa2dc6ccb8e0bcdf9cab7cf0fb5d12f1579b14ea84e'"
```
