# KTCAL

Event-based eye tracking.

### Installation

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-ktcal.txt
```

### Dataset and weights

3ET+ 2025: [official dataset](https://www.kaggle.com/competitions/event-based-eye-tracking-cvpr-2025/data) | [processed data (Baidu; code: hsft)](https://pan.baidu.com/s/11-zaux8WKvGqIOBQuUlK3g?pwd=hsft).

Place `test_aug.h5` in `data/3et/`. Pretrained weights are included in `weights/3et/`.

SEET: [processed data (Baidu; code: nckr)](https://pan.baidu.com/s/1-Aqv_NkDaXMp-zg805egVQ?pwd=nckr).

Place SEET `test_3et.h5` in `data/seet/`. SEET weights are included in `weights/seet/`.

### Testing

From the repository root:

```bash
python -m scripts.evaluate_3et
```

Prints P3/P5/P10, mean pixel error and ms/frame on 8,740 real frames, excluding repeated padding. Results are saved to `local_run/3et_eval.json`.

To use another data path or output file:

```bash
python -m scripts.evaluate_3et --h5 /path/to/test_aug.h5 --output local_run/3et_val_2.json
```

`test_200_200.h5` is also supported via `--h5`. Both files contain the same recordings. See [3ET evaluation details](EVALUATION_3ET.md) for scores, padding and timing definitions.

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
python -m scripts.reproduce_seet --train-h5 data/seet/train_3et.h5 --output local_run/train_seet
```

See [TRAINING.md](TRAINING.md) for the matching environment, training settings and evaluation commands for the new weights.

### Verification

```bash
python -m scripts.verify_3et --expected-report local_run/3et_eval.json --output local_run/3et_verified.json
python -m unittest discover -s tests -t . -p 'test_*.py'
```
