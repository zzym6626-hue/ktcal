# SEET historical checkpoint-budget replay — 2026-12-08

The public training entry point was run again from the provided 3ET initial weights with **20 backbone epochs and one joint image-head epoch**. It recovered the released test P3 **95.80%**, P5 **100%** and P10 **100%**. Mean pixel error was **1.208500 px**, versus reference **1.208517 px**; three-pass median inference time was **1.200648 ms/frame** on the RTX 3090. Trained tensors are not bit-identical to the reference tensors.

## Exact command and scope

From the repository root and the environment in [TRAINING.md](../../TRAINING.md):

```bash
python -m scripts.reproduce_seet --train-h5 data/seet/train_3et.h5 --refiner-epochs 1 --output local_run/train_seet
python -m scripts.evaluate_seet --h5 data/seet/test_3et.h5 --stnet local_run/train_seet/weights/stnet_best.pt --matcher local_run/train_seet/weights/matcher_best.pt --heatmap-checkpoint local_run/train_seet/weights/local_heatmap.pt --cnn-checkpoint local_run/train_seet/weights/local_cnn.pt --output local_run/retrained_seet.json
```

The actual run used the same arrays at absolute machine paths; the full arguments and input/source hashes are preserved in `recipe.json`. The published base was `469493f0368ce4d10a518d440c1a1061b0e95041`, with the explicit `--refiner-epochs` option included in this release. Its default remains eight for compatibility. The command above deliberately requests one.

The historical experiment trained eight head epochs and selected epoch 1. The preceding [eight-epoch reselection audit](../retraining_20261208/README.md) instead selected epoch 8 and obtained 93.475% test P3. The present run replays the already documented checkpoint budget; it does **not** establish that a fresh eight-epoch validation selection reproduces the historical selection. The baseline validation fallback is retained; in this run epoch 1 improved it and was selected.

This historical-budget replay was performed after observing the lower score of the eight-epoch rerun. The one-epoch budget comes from the pre-existing historical checkpoint record and was written down before training this replay, not selected from test scores of its epochs. Test labels did not enter gradient updates or checkpoint selection. The test has been evaluated repeatedly during this reproduction work: this is a recipe replay, not an untouched generalization benchmark or a guarantee for other environments.

## Fine-tuning settings

- Initialize STNet, matcher and both image heads from the provided `weights/3et/` checkpoints. The matcher stays frozen.
- Split the stored SEET training file without reordering: sequences 0–255 for gradients, 256–319 for model selection. Recording/subject identifiers are unavailable, so subject-disjointness is not claimed.
- STNet: 20 epochs, AdamW, batch 8, learning rate 5e-5 to 5e-6 cosine, weight decay 1e-4, Gaussian SimDR supervision, seed 42. The selected backbone is epoch 20 and matches the reference backbone bit for bit.
- Image heads: one complete joint epoch, AdamW 1e-4, weight decay 1e-3, batch 256, gradient clip 5. Use the historical seed/order, float64 tracker centers, fixed ±3-pixel jitter with half unchanged, and float16 33×33 crops from t−1/t/t+1.
- Fixed inference: ten STNet spatial views, median ensemble at temperature .65, raw tracker + .5 heatmap offset + .25 CNN offset, then median15 and Gaussian sigma2. No new model structure or filter search was introduced.

## Actual complete evaluations

| Split | Frames | P3 | P5 | P10 | Mean error (px) | ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| Gradient-training split | 25,600 | 93.4961% | 98.1133% | 99.6484% | 1.231955 | 1.186255 |
| Internal-validation split | 6,400 | 91.0469% | 96.3438% | 99.1250% | 1.473909 | 1.209945 |
| Official test split | 4,000 | 95.8000% | 100.0000% | 100.0000% | 1.208500 | 1.200648 |

All stored frames are scored on the 80×60 grid with strict <3/<5/<10-pixel thresholds. Mean error is Euclidean pixel distance, not squared error. Times are medians of three complete warm inference passes, including both image heads and smoothing; they exclude disk/model loading, scoring and graph capture. Sequence processing uses future context, so this is not single-frame response latency.

## Verification and evidence

The original standalone script was also replayed. Its training and validation crops matched the portable cache exactly: **167,270,400 training values and 41,817,600 validation values**, with zero differences. Both the one-epoch replay and the separate eight-epoch probe are archived here; the eight-epoch probe again selected epoch 8. Thus the historical-budget replay and a new selection across eight epochs must be distinguished.

All three complete evaluations passed independent decoder/filter/pixel-metric and tracker-invariance checks. The independent NumPy decoder preserves the official float32 arithmetic before discrete tracker routing and is additionally crosschecked against Torch; the earlier alternate-decoder sensitivity is documented in the preceding audit. Input arrays/order are unchanged and lossless-compression checks are retained.

The updated full regression suite ran **208 tests: 200 passed, 8 optional checks skipped**, with no failures. It covers explicit/default epoch budgets, rejection of a zero budget, forwarding into the actual training loop, and export of four loadable inference checkpoints.

Recipes, histories, selected epochs, exact source/checkpoint hashes and independent checks are in the JSON files. `original_script_probe/` and `eight_epoch_script_probe/` are machine-path archives for auditing; public reproduction commands are the ones above. Paths in archived recipes/manifests describe the original run layout. No raw dataset or optimizer cache is published. The provided reference weights remain unchanged; rerun checkpoint hashes are recorded separately.
