# Offline image-refined 3ET release

**Protocol correction:** these historical scores/selection histories include repeated padding. The two 3ET HDF5 packings contain the same recordings, not independent splits. See [the corrected evaluation protocol](../../EVALUATION_3ET.md). Legacy `holdout_used` metadata refers to a filename restriction and does not establish independence.

The default command is `python -m scripts.evaluate_3et --device cuda --output local_run/3et_refined.json`.
It evaluates every point in the same 93x100 validation artifact as the earlier release.

- `reference.json`: fresh three-repeat evaluation from the packaged source and inference-only checkpoints.
- `independent_verification.json`: separate Torch expectation decoder, raw tracker counterfactual invariance, independent NumPy median/Gaussian implementation, and direct pixel scoring.
- `tests.log`: complete repository suite, 193 tests passed.
- `reproduction.log`: focused release checks, full evaluation, then independent verification.
- `experiment_report.json` / `experiment_run.log`: earlier experimental-format checkpoint run, retained for provenance.

The packaged reference has P3 92.6774%, P5 97.1398%, P10 99.3011%, mean error 1.4381396604 px.
Three complete-run averages are 1.158514, 1.149400, and 1.158714 ms/frame; median 1.158514 ms/frame.
The independent mean differs by about 2.8e-7 px due to decoding/scoring floating-point round trips; P3/P5/P10 counts and tracker counts agree.

This validation set was repeatedly used to select the added heads, placement, correction weights, and filters.
These results are not an independent test estimate. No final holdout was used and no validation labels enter inference.
All 9,300 points, including difficult and repeated/padded points present in the supplied file, remain scored.

The new post-tracker image heads change final coordinates on every route. Raw low-tier invariance only describes the original tracker before image correction.
All neural views, local heads, transfers, tracking, and postprocessing are included in the reported warm offline total.
The method uses future context and is not a causal response-latency measurement or an RV1106 result.

Training history and original experiment sources are in `docs/experiments/3et_image_refinement_20261130/`.
