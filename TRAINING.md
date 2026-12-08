# Reproduce the released 3ET and SEET adaptation

These commands implement the adaptation recipes for the included weights. Full GPU reruns are recorded in [GPU retraining records](results/retraining_20261208/README.md); the eight-epoch SEET reselection and the matched historical-budget replay are reported separately in [matched SEET reproduction](results/seet_historical_epoch1_20261208/README.md). They start from the included pretrained STNet and matcher in `weights/3et/`; they do not train that original backbone from scratch. SEET additionally starts from the two included 3ET image heads.

**3ET protocol correction:** the historical `test_aug.h5` selection file and `test_200_200.h5` contain the same public evaluation recordings. They are not independent splits. The historical selection procedures below are retained for comparison with the published weights; current evaluation excludes padding and scores all 8740 real frames. See [EVALUATION_3ET.md](EVALUATION_3ET.md).

## Environment

The original runs used Ubuntu 22.04, Python 3.8.20, PyTorch 2.1.0 + CUDA 12.1, NumPy 1.24.1, SciPy 1.10.1, h5py 3.11.0 and an RTX 3090. To match it:

```bash
conda create -n ktcal-reproduce python=3.8.20 -y
conda activate ktcal-reproduce
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-reproduce.txt
```

Run from the repository root. The recipes set four Torch CPU threads and seed 42. Use a CUDA GPU for full training; `--device cpu` is available for functional checks. Allow at least 4 GB of extra disk space for 3ET prediction/patch caches and outputs, or 1 GB for SEET, plus the datasets. Patches are disk-backed float16 arrays; SEET backbone training caches about 1.2 GB of frames in host RAM. No new package is installed by a training script.

## Data and initialization

Download the processed datasets linked in the root README. These recipes require their original sequence order and normalized float32 BinaRep frames:

| File | Required frames shape | Use |
|---|---|---|
| `data/3et/train_aug.h5` | 2608×100×2×60×80 | 3ET gradient training |
| `data/3et/test_aug.h5` | 93×100×2×60×80 | Historical 3ET public-evaluation selection file |
| `data/seet/train_3et.h5` | 320×100×2×60×80 | SEET gradient training + internal validation |
| `data/seet/test_3et.h5` | 40×100×2×60×80 | SEET final evaluation only |

Labels must be `label` (or `labels`) with normalized x/y in the last dimension. No rescaling, alternate split, shuffle of stored sequences, or reprocessing of raw events is part of these recipes. The 200-frame 3ET container is not read during these training commands, but its real recordings were already present in the 100-frame selection file. No untouched 3ET holdout is established by that filename restriction.

The original 3ET training file SHA256 was `228b3bf77284587783c5ed1726e213f8799134edd48f665ade6546686b88b9a6`; validation file SHA256 was `04ab5b392e250b79426bd6fc93b0f4464f000ed8ab38ac925ef8e500affffb7e`. SEET split indices and historical split-file hashes are recorded in `results/seet/split.json` and `results/seet/backbone_config.json`. Repacking an identical array into another HDF5 container can change the file hash; preserve the array contents and order.

The frozen initial STNet SHA256 is `594497e981f43b3113f14f2b928dd97e3d1ce73ec603b19e4e2982e8725a18e0`; matcher SHA256 is `a118055c2a5b64a33db0ff1155722a970655a696c7bfa2ee273c2313a91df77f`. All input-file/checkpoint hashes are saved in the generated `recipe.json`.

## 3ET: train the two image heads

```bash
python -m scripts.reproduce_3et --train-h5 data/3et/train_aug.h5 --val-h5 data/3et/test_aug.h5 --output local_run/train_3et
```

The script generates the original 10-view, temperature-0.65 median STNet predictions (batch 8 for training, batch 1 for validation), then 33×33 log1p event crops from t−1/t/t+1, with neighbors clamped inside each sequence. Prediction centers receive fixed uniform ±3-pixel training jitter, with half left unchanged. Crops are rounded to float16 and fed to the networks as float32. Validation labels never enter crop generation or gradient updates.

Each head starts from its original zero-output initialization and its own seed-42 stream. The historical NumPy `default_rng` draw order and `array_split` batching are retained:

| Head | Epochs | AdamW learning rate | Loss | Selection |
|---|---:|---|---|---|
| CNN | 12 | 2e−4 | Smooth-L1 + .005 offset² | Full correction + MA7 |
| Heatmap | 8 | cosine 3e−4 → 2e−5 | Smooth-L1 + .005 offset² + .05 Gaussian-target CE | Half correction + MA7 |

Both use weight decay 1e−3, gradient clipping 5, and approximately 256 samples per batch (`array_split`, not a fixed-size range loop). A new best checkpoint needs a strict P3 improvement and mean error no worse than the initial STNet baseline. Historical selected epochs were CNN 3 and heatmap 7. The frozen STNet and matcher are copied unchanged to the output.

Evaluate the newly trained weights:

```bash
python -m scripts.evaluate_3et --h5 data/3et/test_aug.h5 --stnet local_run/train_3et/weights/stnet_best.pt --matcher local_run/train_3et/weights/matcher_best.pt --heatmap-checkpoint local_run/train_3et/weights/local_heatmap.pt --cnn-checkpoint local_run/train_3et/weights/local_cnn.pt --output local_run/retrained_3et.json
```

The final blend and filter are fixed to the published configuration: raw tracker + .5 heatmap offset + .25 CNN offset, then median15 and Gaussian sigma2. Their selection followed the original head experiments; the training CLI does not search them again. The historical padding-inclusive 9300-frame selection result was P3 **92.6774%**, P5 **97.1398%**, P10 **99.3011%**, mean **1.43814 px**. Current evaluation on the 8740 real frames gives approximately P3 **93.2952%**, P5 **98.0435%**, P10 **99.2563%**, mean **1.39044 px** with the fixed included weights. The same recordings were repeatedly used for head/configuration selection; neither packing is an independent new test result.

## SEET: fine-tune the backbone and both heads

```bash
python -m scripts.reproduce_seet --train-h5 data/seet/train_3et.h5 --refiner-epochs 1 --output local_run/train_seet
```

There is deliberately no test-file argument in this training entry point. The original training file is split by stored sequence index: **0–255 for gradients**, **256–319 for checkpoint selection**, without shuffling or modifying the official 40-sequence test set. These processed files have no recording/subject IDs, so the internal split is not claimed to be subject-disjoint.

1. Fine-tune STNet from `weights/3et/stnet_best.pt`: attention readout, bidirectional temporal3×1×1, window100, batch8, AdamW 5e−5 → 5e−6 cosine, weight decay1e−4, Gaussian SimDR loss sigma1, no teacher distillation, clip5, 20 epochs, patience6. Select using soft-expectation + MA11 validation P3, then lower mean error on ties. Historical best: epoch20.
2. Produce unsmoothed 10-view STNet + KTCAL tracker centers on the internal train/validation files. Fine-tune the included 3ET heatmap/CNN jointly for the chosen `--refiner-epochs` budget (1 in the command above, 8 by default), AdamW1e−4, weight decay1e−3, batch256 with `torch.randperm`, clip5. Loss: Smooth-L1(.5 heatmap + .25 CNN, target offset) + .005(mean heatmap² + mean CNN²). The original legacy NumPy jitter stream and Torch initialization/order are retained. Select P3 after median15 + Gaussian2; use lower mean error on exact P3 ties. Historical best: epoch1. The initial heads remain a fallback if no epoch improves validation.

The historical run trained the heads for eight epochs and selected epoch 1. The command above fixes the previously documented one-epoch checkpoint budget, while retaining the internal-validation baseline fallback; it does not repeat the eight-epoch selection experiment. To rerun that separate experiment, use `--refiner-epochs 8` and a new output directory. Both outcomes are preserved in the records.

The matcher, view settings, blend weights and final smoothing remain fixed. Each head receives the same raw tracker center; they are not applied sequentially. To use newly reproduced 3ET heads as SEET initialization, pass `--initial-weights local_run/train_3et/weights`; the historical SEET run used the included `weights/3et/` files.

Evaluate only after training/selection completes:

```bash
python -m scripts.evaluate_seet --h5 data/seet/test_3et.h5 --stnet local_run/train_seet/weights/stnet_best.pt --matcher local_run/train_seet/weights/matcher_best.pt --heatmap-checkpoint local_run/train_seet/weights/local_heatmap.pt --cnn-checkpoint local_run/train_seet/weights/local_cnn.pt --output local_run/retrained_seet.json
```

The published 4000-frame test result is P3 **95.80%**, P5/P10 **100%**, mean **1.20852 px**. The official SEET test labels were not used for gradient training or checkpoint selection.

The completed precision-corrected eight-epoch reselection run selected backbone epoch 20 and head epoch 8, producing test P3 **93.475%**, P5 **99.575%**, P10 **100%**, mean **1.254388 px**, and **1.193750 ms/frame** on the RTX 3090. This does **not** reproduce the historical 95.80% score exactly. The tracker prediction cache preserves float64 Kalman coordinates through perturbation and target construction, as the historical code did; cropping still converts centers to float32. Both the initial unmodified run and the corrected run are retained in the [retraining records](results/retraining_20261208/README.md).

## Outputs and verification

Each run requires a **new** `--output` directory and produces:

- `recipe.json`: source/input/checkpoint hashes, arguments and environment.
- `cache/`: generated raw predictions and float16 crop arrays.
- Per-stage histories, best/last head checkpoints, and selection summaries.
- `weights/`: four inference-compatible checkpoints and their SHA256 manifest.
- For SEET, `data/` with the fixed internal split and `backbone/` with optimizer checkpoints/history.

The scripts do not overwrite bundled weights, read the 200-frame 3ET container during training, or automatically score SEET test data. The 100-frame selection file already contains those same 3ET evaluation recordings, as disclosed above. If interrupted, use a new output directory to rerun; automatic optimizer resumption is not implemented.

```bash
python -m unittest tests.ktcal_paper.test_reproduction -v
python -m unittest discover -s tests -t . -p 'test_*.py'
```

The reproduction tests compare CPU parameter updates, losses and selection metrics against the preserved original training scripts, and check patch precision/boundaries and split isolation. Historical sources are in `docs/experiments/3et_image_refinement_20261130/` and `docs/experiments/seet_finetune_20261207/`; their fixed machine paths are archival, not required by the new entry points.

Board-build checks in the full suite additionally need GNU make and a C++ compiler; those checks are skipped when the tools are unavailable. Model export checks may require the optional ONNX packages.

Full GPU training has now been executed for both datasets. The 3ET run used the unmodified base commit and obtained test P3 **93.1808%**, mean **1.406613 px**, and **1.247075 ms/frame**, versus released-weight P3 **93.2952%**. Eight-epoch SEET reselection was run before and after the tracker-cache precision correction; its test gap is documented above. A subsequent explicit historical one-epoch head-budget replay recovered P3 95.80%, P5/P10 100%; see the separate matched-reproduction record. The correction leaves the 3ET STNet-only cache path unchanged. The full regression suite ran 208 tests: 200 passed and 8 optional checks were skipped. See [GPU retraining records](results/retraining_20261208/README.md) for actual histories, hashes, verification scope, training-file statistics and all measured differences.

These recipes do not guarantee byte-identical tensors, identical selected epochs or published accuracy on each rerun. Default evaluation loads the bundled reference weights; the four-checkpoint commands above load the newly trained weights. Preserve that distinction when reporting results. The fixed smoothing uses future context; reported timing is warm sequence processing per frame, not single-frame response latency.
