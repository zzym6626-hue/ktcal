# SEET training reproduction

The documented recipe was rerun from the provided 3ET initialization: **20 STNet epochs and one joint image-head epoch**. On the complete 4,000-frame SEET test file, the new checkpoints obtained **P3 95.80%, P5 100%, P10 100%, mean error 1.208500 px**, and median inference time **1.200648 ms/frame** on the RTX 3090.

## Environment and data

Use the environment in [TRAINING.md](../../TRAINING.md): Ubuntu 22.04, Python 3.8.20, PyTorch 2.1.0+cu121, NumPy 1.24.1, SciPy 1.10.1 and h5py 3.11.0. The run used seed 42 and four Torch CPU threads.

Place `train_3et.h5` and `test_3et.h5` in `data/seet/`. Initialize from the provided `weights/3et/` files. Training sequences 0–255 receive gradient updates; 256–319 are used for internal validation. The matcher remains frozen. The test file is not a training or checkpoint-selection input. Recording/subject identifiers are unavailable, so this split is not claimed to be subject-disjoint.

## Train and test the new weights

```bash
python -m scripts.reproduce_seet --train-h5 data/seet/train_3et.h5 --refiner-epochs 1 --output local_run/train_seet
python -m scripts.evaluate_seet --h5 data/seet/test_3et.h5 --stnet local_run/train_seet/weights/stnet_best.pt --matcher local_run/train_seet/weights/matcher_best.pt --heatmap-checkpoint local_run/train_seet/weights/local_heatmap.pt --cnn-checkpoint local_run/train_seet/weights/local_cnn.pt --output local_run/retrained_seet.json
```

One image-head epoch is the default, so omitting `--refiner-epochs 1` uses the same budget. Each run requires a fresh output directory. The test command explicitly loads all four newly generated checkpoints; the default evaluator command instead loads the bundled reference weights.

STNet uses AdamW, batch 8 and cosine learning rate 5e-5 to 5e-6. The two local heads use joint AdamW at 1e-4, batch 256 and gradient clipping 5. The recorded inference settings use ten views, temperature .65, median ensemble, .5 heatmap plus .25 CNN correction, median15 and Gaussian sigma2. Exact settings and initialization hashes are in `recipe.json` and `backbone_config.json`.

## Measured results

| Split | Frames | P3 | P5 | P10 | Mean error (px) | ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| Gradient-training split | 25,600 | 93.4961% | 98.1133% | 99.6484% | 1.231955 | 1.186255 |
| Internal-validation split | 6,400 | 91.0469% | 96.3438% | 99.1250% | 1.473909 | 1.209945 |
| Official test split | 4,000 | 95.8000% | 100.0000% | 100.0000% | 1.208500 | 1.200648 |

All stored frames are scored on the 80×60 grid with strict <3/<5/<10-pixel thresholds. Mean error is Euclidean distance, not squared error. Timing is the median of three complete warm inference passes, including transfers, both image heads and smoothing; it excludes file/model loading, scoring and graph capture. The model uses sequence context, so this is not single-frame response latency.

## Verification

The complete GPU training run, split indices, histories, selected epochs, exact source/data/checkpoint hashes and independent checks are retained in the JSON files. All three split evaluations passed independent decoder/filter/pixel-metric and tracker-invariance checks. Dataset array values and order were verified unchanged after lossless storage compression.

The reference GPU run explicitly supplied `--refiner-epochs 1`. The current default is now also one; no numerical training or inference operation was changed by that default update. Regression tests exercise the default budget through the complete CPU training/export flow, as well as explicit overrides and rejection of a zero budget.

These are measured recipe-reproduction results on previously evaluated test data, not a new untouched benchmark. The matching run recovered P3/P5/P10, but its parameters are not bit-identical to the reference parameters. Other hardware, libraries and numerical execution can change results; exact scores and latency are not guaranteed on every run. Archived paths describe the original machine. The bundled reference weights remain unchanged; rerun checkpoint hashes are recorded separately.
