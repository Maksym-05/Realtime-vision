# Real-Time Vision: fatigue and posture at the computer

The program analyses the laptop camera image and warns when the eyes close, we yawn or we slouch.

Team: Vladyslav Sklema (196671), Maksym Berezhnytskyi (206458), Anastasiia Harkavchenko (206443).

## What we do

We detect two things: fatigue (closed eyes, yawning) and bad posture (slouching,
leaning towards the screen). Main metric: F1-score (macro).

For fatigue we compare three approaches from the review of existing solutions. Each team
member is responsible for one of them:

| Approach | Input | Model | Data |
|----------|-------|-------|------|
| Face landmarks + classifier | 12 features from MediaPipe points (EAR, MAR, head position) | MLP | DDD (features in `data/processed/fatigue_features.csv`) |
| CNN on eye crops | eye crop, 96×96 px | MobileNetV3-Small (ImageNet weights) | MRL Eye (Kaggle) |
| CNN + LSTM on a sequence | 8 consecutive face frames, 112×112 px | MobileNetV3-Small + LSTM | DDD (Kaggle) |

For comparison there is also a rule without learning: EAR / MAR thresholds (`--fatigue-model threshold`).

For posture: 10 features from MediaPipe body points (neck angle, head position relative to the
shoulders) and an MLP; the demo also calibrates to your own normal position (key C).

That is why `logs/` contains four sanity checks, one for each trained model:

| Folder in `logs/` | Model |
|-------------------|-------|
| `sanity_fatigue_mlp_*` | face landmarks + MLP |
| `sanity_eyes_cnn_*` | CNN on eye crops |
| `sanity_fatigue_cnn_lstm_*` | CNN + LSTM |
| `sanity_posture_mlp_*` | body landmarks + MLP (posture) |

Each folder has `sanity_check.txt` (hyperparameters, loss and accuracy every 10 steps, result),
`metrics.csv` (the same values as a table) and `hparams.json` (hyperparameters).

Image data is split by person: the same person is never in train and val/test at the same time.

## Commands

| Model | Training | Demo |
|-------|----------|------|
| face landmarks + MLP | `--task fatigue --model mlp` | `--fatigue-model mlp` |
| CNN on eye crops | `--task eyes --model cnn` | `--fatigue-model cnn` |
| CNN + LSTM | `--task fatigue --model cnn_lstm` | `--fatigue-model cnn_lstm` |
| posture: body landmarks + MLP | `--task posture --model mlp` | always on |
| EAR / MAR rule | none | `--fatigue-model threshold` |

## Files

```
config.yaml        settings: paths, hyperparameters, demo thresholds
src/config.py      reading config.yaml, paths, random seed
src/features.py    MediaPipe -> features (EAR, MAR, angles); builds the feature CSV
src/data.py        datasets: feature CSV, images, frame sequences, split by person
src/models.py      MLP, CNN, CNN + LSTM
src/train.py       sanity check, training, checkpoints, logs (.txt, metrics.csv, hparams.json, TensorBoard)
src/demo.py        live demo
tests.py           quick code tests
train_colab.ipynb  running on a GPU (Google Colab / Kaggle)
data/processed/    MediaPipe features as CSV
checkpoints/       trained models
logs/              training logs
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux / macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Sanity check (overfitting one batch)

```bash
python -m src.train --task fatigue --model mlp --sanity-check
python -m src.train --task posture --model mlp --sanity-check
python -m src.train --task eyes    --model cnn      --data-dir data/raw/eyes --sanity-check
python -m src.train --task fatigue --model cnn_lstm --data-dir data/raw/ddd  --sanity-check --batch-size 8
```

Every run creates `logs/sanity_<task>_<model>_<time>/` with `sanity_check.txt`,
`metrics.csv` and `hparams.json`. The log ends with `Sanity Check PASSED`.

The CNN and CNN + LSTM are easiest to run on a GPU: `train_colab.ipynb` in Google Colab downloads
the data from Kaggle, runs the sanity checks and a short training, and finally downloads `logs/` and `checkpoints/`.

## Training

```bash
python -m src.train --task fatigue --model mlp
```

Saves `checkpoints/<task>_<model>_best.pt` (best val F1) and `_last.pt` (last epoch).
Plots and hyperparameter comparison: `tensorboard --logdir logs` (SCALARS and HPARAMS tabs).

## Demo

```bash
python -m src.demo --source webcam                          # MLP
python -m src.demo --source webcam --fatigue-model cnn      # CNN (checkpoints/eyes_cnn_best.pt)
python -m src.demo --source webcam --fatigue-model cnn_lstm # CNN + LSTM (checkpoints/fatigue_cnn_lstm_best.pt)
python -m src.demo --source folder_with_images              # images instead of the camera
```

Keys: C save your normal position, R forget it, L show / hide landmarks, Q quit.

## Features from your own image dataset

```bash
python -m src.features --task fatigue --input-dir data/raw/fatigue_ddd
```
