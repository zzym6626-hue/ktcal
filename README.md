# KTCAL

Event-based eye tracking.

### Installation

Reference environment: Linux with an NVIDIA CUDA GPU.

```bash
git clone https://github.com/zzym6626-hue/ktcal.git
cd ktcal
conda create -n ktcal python=3.8.20 -y
conda activate ktcal
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-reproduce.txt
```

### Dataset and weights

3ET+ 2025: [official dataset](https://www.kaggle.com/competitions/event-based-eye-tracking-cvpr-2025/data) | [processed data (Baidu; code: hsft)](https://pan.baidu.com/s/11-zaux8WKvGqIOBQuUlK3g?pwd=hsft).

Place `train_aug.h5` and `test_aug.h5` in `data/3et/` (only the test file is needed for testing). Pretrained weights are included in `weights/3et/`.

SEET: [processed data (Baidu; code: nckr)](https://pan.baidu.com/s/1-Aqv_NkDaXMp-zg805egVQ?pwd=nckr).

Place SEET `train_3et.h5` and `test_3et.h5` in `data/seet/` (only the test file is needed for testing). SEET weights are included in `weights/seet/`.

### Testing

From the repository root:

```bash
python -m scripts.evaluate_3et
```

Prints P3/P5/P10, mean pixel error and ms/frame on all 9,300 frames in `test_aug.h5`, including 560 repeated padding frames. Results are saved to `local_run/3et_eval.json`.

To use another data path or output file:

```bash
python -m scripts.evaluate_3et --h5 /path/to/test_aug.h5 --output local_run/3et_test_2.json
```

The default 3ET result uses `test_aug.h5`:

| Frames | P3 | P5 | P10 | Mean error (px) | ms/frame |
|---:|---:|---:|---:|---:|---:|
| 9,300 | 92.68% | 97.14% | 99.30% | 1.438 | 1.164 |

Scores and timing include repeated padding. See [3ET evaluation details](EVALUATION_3ET.md) for the verified report and optional real-frame-only comparison.

SEET:

```bash
python -m scripts.evaluate_seet
```

Results are saved to `local_run/seet_test.json`. To use another path:

```bash
python -m scripts.evaluate_seet --h5 /path/to/test_3et.h5 --output local_run/seet_test_2.json
```

### Training

```bash
python -m scripts.reproduce_3et --train-h5 data/3et/train_aug.h5 --val-h5 data/3et/test_aug.h5 --output local_run/train_3et
python -m scripts.reproduce_seet --train-h5 data/seet/train_3et.h5 --refiner-epochs 1 --output local_run/train_seet
```

Training starts from the included 3ET weights. SEET uses 20 backbone epochs and one image-head epoch by default; see [matched SEET reproduction](results/seet_historical_epoch1_20261208/README.md). Testing defaults to the included dataset-specific weights; to test your newly trained weights, use the four checkpoint paths shown in [TRAINING.md](TRAINING.md). Use a new output path for each run.

See [GPU reproduction records](results/retraining_20261208/README.md) for measured results and differences from the published scores. Timing depends on the hardware.

### Verification

```bash
python -m scripts.verify_3et --expected-report local_run/3et_eval.json --output local_run/3et_verified.json
python -m unittest discover -s tests -t . -p 'test_*.py'
```
