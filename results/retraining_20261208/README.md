# GPU training reproduction

The documented 3ET and SEET recipes have completed GPU runs with subsequent evaluation of their newly trained weights.

| Dataset | Training recipe | Test P3 | P5 | P10 | Mean error (px) | ms/frame |
|---|---|---:|---:|---:|---:|---:|
| 3ET | Saved rerun predictions rescored on all 9,300 stored frames | 92.5699% | 97.1935% | 99.2903% | 1.451509 | 1.171982 |
| SEET | STNet 20 epochs; joint image heads 1 epoch | 95.8000% | 100.0000% | 100.0000% | 1.208500 | 1.200648 |

The default 3ET test now uses all 9300 stored frames of `test_aug.h5`, including 560 repeated padding frames. `3et/processed_frame_rescore.json` applies that scope to the saved rerun predictions and reports the original per-processed-frame timing; it is a rescore, not a new training/inference run. Original 8740-real-frame reports remain as immutable archives. The fresh provided-weight default report is linked in [3ET evaluation](../../EVALUATION_3ET.md). These public recordings previously participated in selection, so they are not a new independent holdout.

The complete [SEET instructions and records](../seet_historical_epoch1_20261208/README.md) describe the verified 20+1 recipe and all three evaluated splits. Use the matching [training environment and four-checkpoint test commands](../../TRAINING.md). Default testing loads bundled weights; the training examples generate new weights in their output directory.

Times are RTX 3090 three-pass medians of warm sequence inference, not optimizer-step or single-frame response latency. Identical scores, parameters and latency on every environment are not guaranteed.
