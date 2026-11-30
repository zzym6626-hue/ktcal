# KTCAL

Offline event-based eye tracking with STNet, Kalman/template tracking, and image-conditioned local coordinate refinement.

### Installation

Use Python 3.10 and a PyTorch-compatible NVIDIA driver for CUDA evaluation:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-ktcal.txt
```

### Dataset and weights

3ET+ 2025: [official dataset](https://www.kaggle.com/competitions/event-based-eye-tracking-cvpr-2025/data) | [processed 100-frame data (Baidu; code: hsft)](https://pan.baidu.com/s/11-zaux8WKvGqIOBQuUlK3g?pwd=hsft).

Place `test_aug.h5` in `data/3et/`. Evaluation uses all **93 x 100 = 9,300 frames**, with an independent tracker state per 100-frame sequence. Inputs contain `frames` shaped `[93,100,2,60,80]` and normalized `label`/`labels` coordinates. Dataset files are not included.

All inference checkpoints are included in `weights/3et/`: the frozen `stnet_best.pt` and `matcher_best.pt`, plus the new `local_heatmap.pt` and `local_cnn.pt`. Hashes and checkpoint formats are recorded in `manifest.json` and `refinement_manifest.json`. Both new refiners are required; replacing the STNet file alone does not reproduce the new method.

### Offline evaluation

From the repository root:

```bash
python -m scripts.evaluate_3et --device cuda --output local_run/3et_refined.json
```

The command runs three complete repetitions and saves the JSON report and matching `.npz` predictions. It prints P3/P5/P10, mean pixel error, and median sequence-processing time per frame. Existing output files are never overwritten.

For another data location or a single accuracy run:

```bash
python -m scripts.evaluate_3et --h5 /path/to/test_aug.h5 --device cuda \
  --repeats 1 --output local_run/3et_refined_2.json
```

`--device cpu` is supported but much slower. The final holdout `test_200_200.h5` is excluded from this validation entry point.

### Current results and pipeline

| Version | P3 | P5 | P10 | Mean error | ms/frame |
| --- | --- | --- | --- | --- | --- |
| Earlier STNet + KTCAL + MA7 | 91.11% | 96.45% | 99.25% | 1.614 px | about 1.04-1.05 |
| **Current image-refined offline model** | **92.68%** | **97.14%** | **99.30%** | **1.438 px** | **about 1.16** |

Reference environment: RTX 3090, FP32, PyTorch 2.1.0+cu121. [Reports and reproduction evidence](results/3et_offline_refined/README.md) contain exact repeated timings and environment. These are **validation-selected results**, not independent test results or a complete reproduction of every paper metric; P5 remains below the paper's reported value.

```text
100-frame input -> 10-view STNet soft decode + coordinate median
 -> KTCAL: Kalman + local matching + gated correction
 -> local CNN/heatmap image correction -> median15 + Gaussian(sigma=2)
```

The two image heads inspect 33x33 patches around the original tracker coordinate using frames `t-1,t,t+1`; neighbors never cross sequence boundaries. Correction is `tracker + 0.5*heatmap_offset + 0.25*cnn_offset`. The refiners add **217,459 parameters**, for **2,302,929 total parameters**. They were fitted on `train_aug.h5`; validation was used for model/configuration selection. No validation labels enter inference. Errors use 80x60 pixel Euclidean distance and strict `error < 3/5/10`; no difficult frames are removed.

This is an **offline** method using future context. Its ms/frame is warm complete-sequence processing divided by frame count, including all STNet views, transfers, matching, KF, ROI extraction, both image heads, and final smoothing. Loading, scoring, and first graph capture are excluded. It is not causal response latency. All frames receive visual refinement; raw KF route percentages are neither final pure-KF output percentages nor network-skip rates.

### Verification

After evaluation, independently reload weights, decode with Torch, check raw low-tier invariance, and recompute filtering and pixel metrics:

```bash
python -m scripts.verify_3et --expected-report local_run/3et_refined.json \
  --output local_run/3et_refined_verified.json
python -m unittest discover -s tests -t . -p 'test_*.py'
```

Keep the source, weights, data, and configuration together: the verifier rejects changed source/weight/data hashes and also supports earlier reports. Raw tracker invariance does not mean the final refined low-tier output is pure KF.

### Hardware scope

Existing RV1106/ONNX experiments concern the earlier backbone/pipeline. The new image refiners are not part of a verified RV1106 deployment. GPU timings above are not board latency, power, or memory measurements.
