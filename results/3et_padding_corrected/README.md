# Padding-aware 3ET evaluation

See [EVALUATION_3ET.md](../../EVALUATION_3ET.md) for real-frame counts, selection history and timing definitions. The 100/200-frame files contain the same recordings. These are public-evaluation results, not independent holdout measurements.

`packing100.json` and `packing200.json` are new fixed-weight GPU measurements using 8740 real frames; each has an independent Torch-decoder/NumPy-filter verification report. The audit establishes the repeated padding and byte-identical overlap. `padding_aware_protocol_correction.json` rescored the earlier 10000-processed-frame run without changing predictions; its timing is that historical run.
