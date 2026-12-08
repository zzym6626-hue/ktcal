# GPU retraining records — 2026-12-08

These are completed training runs, followed by evaluation of their newly produced checkpoints. The base repository commit was `f3cd899d485741b2d08f3015b062a8df1cba8ea6`. The SEET corrected run includes the tracker-cache precision fix shipped with these records; its exact source hashes are in the recipe and source audit. The 3ET run used the unmodified base commit. The correction changes only the tracker-enabled SEET cache path, preserving the 3ET STNet-only float32 path.

Environment: Ubuntu 22.04, Python 3.8.20, PyTorch 2.1.0+cu121, NumPy 1.24.1, SciPy 1.10.1, h5py 3.11.0, RTX 3090, four Torch CPU threads, seed 42. Commands and initialization files are documented in [TRAINING.md](../../TRAINING.md).

A later explicit [historical one-epoch head-budget replay](../seet_historical_epoch1_20261208/README.md) recovered test P3 95.80%, P5/P10 100%. The records below remain the results of eight-epoch reselection and its precision audit.

## Actual test results

| Run | Scored frames | P3 | P5 | P10 | Mean error (px) | ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| 3ET released weights | 8,740 | 93.2952% | 98.0435% | 99.2563% | 1.390440 | 1.232435 |
| 3ET full GPU rerun | 8,740 | 93.1808% | 98.1007% | 99.2449% | 1.406613 | 1.247075 |
| SEET released weights | 4,000 | 95.8000% | 100.0000% | 100.0000% | 1.208517 | 1.202731 |
| SEET unmodified GitHub rerun | 4,000 | 93.1750% | 99.5750% | 100.0000% | 1.269760 | 1.214267 |
| SEET precision-corrected rerun | 4,000 | 93.4750% | 99.5750% | 100.0000% | 1.254388 | 1.193750 |

**The eight-epoch SEET validation reselection below did not recover the released model's 95.80% test P3.** The corrected rerun obtained 93.475%, 2.325 percentage points lower. The 3ET rerun was 0.1144 percentage points below its released model. These measurements establish that the commands complete and quantify their differences; they do not guarantee identical scores, selected epochs or checkpoint tensors. Bundled reference weights have not been replaced with the rerun weights.

For 3ET, only repeated tail padding is excluded: 8,740 real evaluation frames remain. Both processed evaluation containers contain the same recordings, and those recordings previously participated in head/configuration selection. This is not a new independent generalization test.

For SEET, the complete 40-sequence, 4,000-frame official test file is scored. The stored training-file split stays at sequences 0–255 for gradients and 256–319 for model selection. Test labels are not used for gradient updates or checkpoint selection. No subject-disjoint claim is made because these processed files lack recording/subject identifiers. Test evaluation was repeated during the reproduction audit; these are debugging/reproduction records, not a previously unseen external benchmark.

## Training-file statistics

The following are inference measurements of the final selected checkpoints on their training-file splits, not optimizer-step timing.

| Split | Scored frames / occurrences | P3 | P5 | P10 | Mean error (px) | ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| 3ET augmented training-window occurrences | 256,628 | 97.9749% | 99.3251% | 99.7830% | 0.893192 | 1.216538 |
| SEET gradient-training split | 25,600 | 95.9102% | 98.6172% | 99.6602% | 0.868998 | 1.190911 |
| SEET internal-validation split | 6,400 | 91.2500% | 96.8281% | 99.1406% | 1.404813 | 1.179882 |

The 3ET training count includes four augmentations and overlapping 100-frame windows with stride 50; it is not a count of distinct original frames. The 33,557 unaugmented distinct-frame scores, using each frame's first containing window, are retained separately in `3et/comparison.json`. SEET split scores retain every stored frame. Selection histories use their documented prediction-cache batch sizes; the complete post-training evaluator uses batch size one, so selection and post-training validation scores can differ slightly.

Timing is the median of three complete warm inference passes. It includes host/device transfers, all ten STNet views, tracker, both local image heads and smoothing. It excludes file/model loading, scoring and graph capture. Sequence processing uses future context; these numbers are not single-frame response latency. 3ET timings include padding computation and divide by real scored frames; reports also retain per-processed-frame timing. GPU/CPU conditions affect timings.

## SEET cache-precision correction and remaining gap

The first full run used the unmodified GitHub entry point. Its backbone parameters matched the released backbone exactly, but test P3 was 93.175% and the selected image-head epoch was 8 rather than the historical epoch 1. The first-run evidence is preserved under [`seet/unmodified_attempt/`](seet/unmodified_attempt/).

The historical SEET tracker stores float64 Kalman coordinates. The portable prediction cache had rounded them to float32 before perturbation and target construction. That changed subpixel crops/targets. `ktcal_paper/reproduction.py` now preserves the tracker output precision; a regression test verifies both the float64 tracker path and unchanged float32 STNet-only path.

A second complete 20-epoch backbone and 8-epoch joint-head run was executed from the released initial checkpoints. Training and validation tracker caches now match the historical float64 arrays **bit for bit**; input frames, labels and sequence ordering also match. The backbone again matches the published parameters exactly. The corrected run still selected head epoch 8 and obtained test P3 93.475%; historical head epoch 1 and 95.80% P3 were not reproduced. The remaining image-head numerical/selection difference has not been fully isolated. No checkpoint was changed on the basis of test accuracy.

The remote original input copy was incomplete, so the complete local original was losslessly compressed for transport. Frame/label array hashes and comparisons to both historical splits verified exact values and order. This only changes the HDF5 container, not the dataset or split. See `seet/input_compression_audit.json` and `seet/input_verified.json`.

## Verification and files

- Full regression suite: **207 tests run, 199 passed, 8 skipped**, no failures; see [`full_tests.log`](full_tests.log). The skips concern optional export/native build dependencies.
- Corrected recipe checks on the GPU host: **9 passed**, including preservation of SEET tracker precision and numerical comparisons to archived training logic.
- Actual training histories, selected epochs, source/data/checkpoint hashes and independent metric checks are retained for both datasets. 3ET selected CNN epoch 3 and heatmap epoch 7; SEET selected backbone epoch 20 and joint-head epoch 8.
- SEET verification independently implements the official float32 NumPy decode arithmetic, median/Gaussian filters and pixel scoring, and crosschecks the decoder with Torch. Preserving decode arithmetic matters before discrete tracker gates: in the initial test the alternate Torch decoder differed by at most 0.0000153 px at ensembled global coordinates but could change a later route. The first alternate-decoder strict mean-error check failed and is preserved, with its diagnosis in `seet/verification_precision_note.json`. No inference predictions or metric thresholds were changed to pass verification.
- `3et/helpers/` and `seet/helpers/` are exact evaluation-wrapper archives from the runs and include machine-specific paths. They are evidence, not replacement public training entry points. Use the commands in `TRAINING.md` for training and testing; extra split-statistic wrappers are archived for inspection.
- Rerun checkpoint hashes are in each `retrained_weights_manifest.json`. Paths inside archived recipes/manifests refer to their original run layout. The reference weights under `weights/3et/` and `weights/seet/` remain the released models; their test results and the rerun results are distinct.

These are one seed-42 reproduction audits in the recorded environment, not multi-seed confidence estimates or cross-hardware guarantees.
