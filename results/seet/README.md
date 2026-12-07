# SEET evaluation

Fine-tuned model: P3 95.80%, P5/P10 100%, mean error 1.2085 pixels on all 4,000 test frames. Pixel errors use the 80x60 grid and strict thresholds.

The official training file contains 320 sequences. Sequences 0-255 were used for gradient training, and 256-319 for checkpoint selection. Recording/subject IDs are unavailable in these processed files, so this internal split is not claimed to be subject-disjoint. The official 40-sequence test file was used for the fixed transfer baseline and final evaluation, without gradient training or checkpoint selection.

STNet was fine-tuned for 20 epochs (best: epoch 20); the local image heads were jointly fine-tuned for 8 epochs (best: epoch 1). Matcher weights, 10 spatial views, temperature 0.65, refinement weights 0.5/0.25, median window 15, and Gaussian sigma 2 were retained from the 3ET model.

`reference.json` records the published evaluator run, checkpoint/source hashes, and three repetitions. Timing is warm 100-frame processing divided by frame count, includes both image heads, uses future context, and excludes disk/model loading. It is not single-frame response latency.

`comparison.json` preserves the original baseline/fine-tuning comparison; its timing comes from the original experiment. Training history, split indices, weight hashes, and an independent pixel-score check are included alongside it. No dataset files are included.
