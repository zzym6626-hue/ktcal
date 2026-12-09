# 3ET default test protocol

The default test file is **`data/3et/test_aug.h5`**, with **93×100 = 9,300 stored frames**. All stored frames are scored, including **560 repeated padding frames**; the file contains 8,740 original real frames. The same scope is used for P3/P5/P10, mean error and the default ms/frame denominator.

## Commands

From the repository root, with the data and provided weights installed as described in README:

```bash
python -m scripts.evaluate_3et
python -m scripts.verify_3et --expected-report local_run/3et_eval.json --output local_run/3et_verified.json
```

To state the default explicitly:

```bash
python -m scripts.evaluate_3et --h5 data/3et/test_aug.h5 --scoring-frames processed --output local_run/3et_9300.json
```

## Reference result

Fresh RTX 3090 inference, three timed repeats, with unchanged provided weights:

| Data file | Scored frames | P3 | P5 | P10 | Mean error (px) | ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| test_aug.h5 | 9,300 | 92.6774% | 97.1398% | 99.3011% | 1.438140 | 1.164147 |

The reference report and independent verification are in [`results/3et_test_aug_9300/`](results/3et_test_aug_9300/). Pixel thresholds are strict <3/<5/<10 on the 80×60 grid. Mean error is average Euclidean pixel distance, not mean squared error. Frame count and padding inclusion must accompany comparisons: padding-inclusive results are not directly comparable to baselines that trim padding.

## Optional real-frame comparison

```bash
python -m scripts.evaluate_3et --scoring-frames real --output local_run/3et_real.json
```

This scores the same predictions on 8,740 original frames, excluding only deterministic repeated tails: P3 **93.2952%**, P5 **98.0435%**, P10 **99.2563%**, mean **1.390440 px**. It is a separate scoring scope, not the default test result. The optional real-frame smoke/independent check retained in the new reference folder used one timed repeat; it is not a three-repeat latency reference.

Reports expose `scoring_frames`, `processed_frames`, `real_frames`, `padding_frames`, `included_padding_frames`, `scored_frames` and the timing denominator. NPZ output keeps the original `real_mask` plus the selected `scoring_mask`. The evaluator verifies the known recording layout and repeated tails even when padding is included. It does not choose frames using prediction errors. All real blink/failure frames remain scored.

## Inference and timing

The checkpoints, ten spatial views, tracker, image-head blend (.5/.25), median15 and Gaussian2 are unchanged. Only scoring scope and its denominator changed. Timing includes transfers, STNet views/decoding, tracker, ROI extraction, both heads and smoothing; it excludes file/model loading, scoring and graph capture. It is warm sequence processing per frame, not single-frame response latency, and varies with hardware/load.

## Data provenance and comparison limits

`test_aug.h5` and `test_200_200.h5` contain the same 11 public evaluation recordings, in different packings. The latter contains 10,000 stored frames, including 1,260 padding frames, and is not the default reference file. Including padding therefore gives different scores for the two files. Do not report a result from one packing as a result from the other. The old overlap audit and real-frame reports remain under `results/3et_padding_corrected/` as archives.

These evaluation recordings previously participated in head/configuration selection. Calling this file the project test set does not make it a new untouched independent holdout. The full current model has 2,302,929 parameters; the ten-view full-pipeline FLOPs have not been reprofiled.
