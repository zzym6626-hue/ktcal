# GPU training reproduction

The documented 3ET and SEET recipes have completed GPU runs with subsequent evaluation of their newly trained weights.

| Dataset | Training recipe | Test P3 | P5 | P10 | Mean error (px) | ms/frame |
|---|---|---:|---:|---:|---:|---:|
| 3ET | Frozen provided STNet/matcher; CNN 12 epochs, heatmap 8 epochs | 93.1808% | 98.1007% | 99.2449% | 1.406613 | 1.247075 |
| SEET | STNet 20 epochs; joint image heads 1 epoch | 95.8000% | 100.0000% | 100.0000% | 1.208500 | 1.200648 |

The 3ET reports, histories, source/input/checkpoint hashes and independent checks are under `3et/`. Its reported training set contains augmented overlapping window occurrences; its test score includes all 8,740 real evaluation frames and excludes repeat-last padding. These public evaluation recordings previously participated in model/configuration selection, so this is not an independent new test result.

The complete [SEET instructions and records](../seet_historical_epoch1_20261208/README.md) describe the verified 20+1 recipe and all three evaluated splits. Use the matching [training environment and four-checkpoint test commands](../../TRAINING.md). Default testing loads bundled weights; the training examples generate new weights in their output directory.

Times are RTX 3090 three-pass medians of warm sequence inference, not optimizer-step or single-frame response latency. Identical scores, parameters and latency on every environment are not guaranteed.
