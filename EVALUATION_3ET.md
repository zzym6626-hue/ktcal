# 3ET evaluation protocol correction

`test_aug.h5` (93×100 frames) and `test_200_200.h5` (50×200 frames) contain the **same 11 public evaluation recordings**. They are different packings, not independent validation/test splits. A raw-frame and label SHA256 audit matched all 93 windows of the first file to windows of the second. The seven extra 100-frame windows contain only repeated padding.

The recording IDs/order and original lengths are taken from [TDTracker test.py](https://github.com/rhwxmx/TDTracker/blob/main/test.py):

| Recording | Real frames |
|---|---:|
| 1_1 | 699 |
| 2_2 | 565 |
| 3_1 | 672 |
| 4_2 | 412 |
| 5_2 | 669 |
| 6_4 | 905 |
| 7_5 | 1039 |
| 8_2 | 736 |
| 8_3 | 1160 |
| 10_2 | 645 |
| 12_4 | 1238 |
| Total | 8740 |

The 100-frame packing has 560 padding frames; the 200-frame packing has 1260. The evaluator verifies that each declared padding tail repeats the last real frame and label. It refuses a mismatched layout/tail rather than guessing a mask from coordinate repetitions or prediction errors. All real frames, including blink/failure frames, remain in the score.

## Commands

Place either original processed file in `data/3et/`. Run from the repository root:

```bash
python -m scripts.evaluate_3et
python -m scripts.verify_3et --expected-report local_run/3et_eval.json --output local_run/3et_verified.json
```

For the 200-frame packing:

```bash
python -m scripts.evaluate_3et --h5 data/3et/test_200_200.h5 --output local_run/3et_200_eval.json
python -m scripts.verify_3et --expected-report local_run/3et_200_eval.json --output local_run/3et_200_verified.json
```

Reproduce the overlap/padding audit without inference:

```bash
python -m scripts.audit_3et_packings
```

Inference remains fixed at 100-frame windows. Each 200-frame source block becomes two consecutive 100-frame windows; there is no context mixing across original recordings. The 10 views, checkpoints, tracker settings, head weights (.5/.25), median15 and Gaussian2 are unchanged. Padding remains part of the network context/computation; only its score contribution is masked. No model has been retrained for this correction.

## Scores and timing

The fixed published weights score approximately P3 **0.932952**, P5 **0.980435**, P10 **0.992563**, mean pixel error **1.39044 px** on all 8740 real frames. The last value is average Euclidean distance, not mean squared error. P10 rounds to 0.993 at three decimals but is slightly below a strict 0.993 target.

The default `median_ms_per_frame` is now total timed computation divided by **8740 real scored frames**. `median_ms_per_processed_frame` divides the same time by the actual processed count (9300 or 10000). Reports expose both counts and both denominators. Computation for padding is included, and disk/model loading, scoring and graph capture are excluded. Timing is warm sequence processing using future context, not single-frame response latency. It can differ between the two packings because one processes seven additional padding-only windows.

The earlier 200-frame run took about **1.15008 ms per processed frame**, or **1.31588 ms per real scored frame**. Do not copy one denominator's result into a table using the other. New measured reference reports are in `results/3et_padding_corrected/`.

New fixed-weight RTX 3090 measurements (median of three repeats):

| Packing | Processed frames | Real scored frames | ms / real frame | ms / processed frame |
|---|---:|---:|---:|---:|
| 93×100 | 9300 | 8740 | 1.23243 | 1.15822 |
| 50×200 | 10000 | 8740 | 1.32116 | 1.15469 |

Both runs give the same P3/P5/P10, and mean error agrees within 0.000001 px. Independent decoding/filtering/scoring checks pass for both.

The full current model has **2,302,929 parameters**: STNet 2,085,420; matcher 50; heatmap head 119,345; CNN head 98,114. A full-pipeline FLOPs count including the 10 views and new heads has not been recomputed. An older 2.28M/150.24M table entry is not a measurement of this full current pipeline.

## Model-selection history

These public evaluation recordings were used for head/checkpoint and smoothing selection. They must not be presented as an untouched independent holdout. The portable training recipes preserve that historical selection procedure so that existing weights remain reproducible. For a new independent generalization experiment, define training/validation by recordings within the training pool and retain separate recordings or an official hidden test set that is not used for selection.

The earlier 9300-frame validation score (P3 92.68%, mean1.43814) and 10000-frame score (P3 90.19%, mean1.64798) included padding. Their raw reports remain as historical measurements, with this correction superseding their evaluation-set/denominator interpretation. The difference between those two padded scores is not evidence of a validation-to-unseen-test generalization gap.
