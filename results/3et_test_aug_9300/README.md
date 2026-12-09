# Default 3ET test: test_aug.h5, all 9300 frames

`reference.json` is a fresh three-repeat RTX 3090 run of the default evaluator. It includes 560 repeated padding frames in accuracy and timing denominators. `independent_verification.json` reproduces its decoding/tracker/refinement/filtering/scoring checks. `real_frame_comparison.json` and its verification exercise the optional 8740-frame scope with one timing repeat. Same weights and inference configuration are used in both modes; no retraining was performed.

See [evaluation instructions](../../EVALUATION_3ET.md). Full regression suite: 210 tests, 202 passed, 8 optional skips. The referenced data file is not included in the repository.
