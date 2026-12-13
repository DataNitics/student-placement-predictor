# PyTorch Experiment

A separate experiment folder testing a small **PyTorch (`torch`)** neural network on the same student status dataset and split as [`../ml-project-starter/`](../ml-project-starter/).

## Dataset

- **Source:** [`../ml-project-starter/data/students_raw.csv`](../ml-project-starter/data/students_raw.csv) (30-row synthetic starter CSV).
- **Features (`X`):** `hours_studied`, `classes_attended`, `study_mode` (dropped leakage column `status_text` and target `needs_help_status`).
- **Target (`y`):** `needs_help_status` (`0` = needs help, `1` = likely okay).

## Model & Flow

- **Split:** 80% train (24 rows), 20% test (6 rows), `random_state=42`, `stratify=y` (same split as `ml-project-starter/train.py`).
- **Preprocessing:** `ColumnTransformer` (median imputation + `StandardScaler` for numbers; `"unknown"` imputation + `OneHotEncoder` for categories), fit on `X_train` **only**.
- **Model:** `nn.Sequential(Linear(input_dim, 8), ReLU(), Linear(8, 1), Sigmoid())` trained with `BCELoss` and `Adam(lr=0.05)` for 100 epochs (`torch.manual_seed(42)`).

## Evaluation Result

```text
Epoch   1/100 - Train Loss: 0.6767
Epoch  50/100 - Train Loss: 0.0004
Epoch 100/100 - Train Loss: 0.0002

Split: 80% train (24 rows), 20% test (6 rows), random_state=42
Metric: accuracy
Test accuracy: 1.0
New student prediction: 0 (probability: 0.017)
```

> Note: This is a tiny 30-row synthetic dataset (6 held-out test rows). PyTorch adds unnecessary complexity for a dataset this small; `LogisticRegression` in `ml-project-starter/train.py` remains the cleaner baseline.

## How to Run

```bash
pip install -r requirements.txt
python train_torch.py
```
