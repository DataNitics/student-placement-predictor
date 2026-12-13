# Student Status Classifier — ML Practice Repo

A complete, reproducible machine learning starter repository predicting whether a student **needs help (`0`)** or is **likely okay (`1`)** before exams based on study hours, class attendance, and study mode.

## Problem Card

- **Task:** Binary classification (`0` = needs help, `1` = likely okay)
- **Rows:** One student per row
- **Goal:** Flag students who may need extra support early enough to step in
- **Frameworks used:** `scikit-learn` (main project) and `torch` / PyTorch (separate experiment folder)

## Repository Structure

| Path | Purpose |
| --- | --- |
| [`train.py`](train.py) | Root starter script (`DecisionTreeClassifier` on `data/students.csv`) |
| [`data/students.csv`](data/students.csv) | 30-row synthetic CSV (clean numeric features) |
| [`requirements.txt`](requirements.txt) | Root dependencies (`scikit-learn`, `pandas`) |
| [`ml-project-starter/`](ml-project-starter/) | Main leakage-free scikit-learn pipeline (`Pipeline` + `ColumnTransformer`) |
| [`ml-project-starter/data/students_raw.csv`](ml-project-starter/data/students_raw.csv) | 30-row synthetic raw CSV (includes missing values, text category, and leakage column) |
| [`ml-project-starter/train.py`](ml-project-starter/train.py) | Marked 7-step flow: `[LOAD]` → `[X/y]` → `[SPLIT]` → `[MODEL]` → `[FIT]` → `[PREDICT]` → `[METRIC]` |
| [`ml-project-starter/compare_models.py`](ml-project-starter/compare_models.py) | Side-by-side comparison of 4 scikit-learn classification model families on the same split |
| [`ml-project-starter/notes.md`](ml-project-starter/notes.md) | 30-second pitch, feasibility check, and problem card notes |
| [`torch-experiment/train_torch.py`](torch-experiment/train_torch.py) | Separate PyTorch (`torch 2.15.0+cpu`) neural network experiment on the same split |
| [`regression-projects/exam_score_regression.py`](regression-projects/exam_score_regression.py) | Regression project predicting continuous exam score (0–100) |
| [`regression-projects/house_rent_regression.py`](regression-projects/house_rent_regression.py) | Regression project predicting monthly house rent (INR) with mixed numeric + categorical features |

## Dataset Source

Both [`data/students.csv`](data/students.csv) and [`ml-project-starter/data/students_raw.csv`](ml-project-starter/data/students_raw.csv) are **synthetic CSVs created manually for this repository** (30 rows each: 15 labeled `0`, 15 labeled `1`).

> **Honest reporting note:** Because both datasets are small, synthetic, and easily separable, high test accuracy confirms the pipelines run correctly without leakage—it is **not** proof of real-world prediction accuracy.

## Features, Leakage Check, and Label

| Column | Role | Notes |
| --- | --- | --- |
| `hours_studied` | Feature | Weekly hours spent studying (2 missing in `students_raw.csv`, imputed with train median) |
| `classes_attended` | Feature | Number of classes attended |
| `study_mode` | Feature | `solo`, `group`, or `mixed` in `students_raw.csv` (2 missing → `"unknown"`, one-hot encoded) |
| `status_text` | **Dropped (leakage)** | Directly reveals the label in `students_raw.csv` |
| `student_id` | **Dropped (ID)** | Excluded cleanly if present |
| `needs_help_status` | **Label (`y`)** | `0` = needs help, `1` = likely okay |

## Summary of All Test Results

All splits use `random_state=42` and `stratify=y`. Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) in `ml-project-starter/` and `torch-experiment/` is fit on **`X_train` only**.

| Script | Dataset | Split | Model Family | Metric | Test Score | Sample Prediction (`[3, 5]` / `solo`) |
| --- | --- | --- | --- | --- | --- | --- |
| [`train.py`](train.py) | `data/students.csv` | 70/30 (21/9) | `DecisionTreeClassifier` | Accuracy | **`1.00`** | `0` (needs help) |
| [`ml-project-starter/train.py`](ml-project-starter/train.py) | `students_raw.csv` | 80/20 (24/6) | `LogisticRegression` (baseline) | Accuracy | **`1.0`** | `0` |
| [`ml-project-starter/compare_models.py`](ml-project-starter/compare_models.py) | `students_raw.csv` | 80/20 (24/6) | `LogisticRegression` | Accuracy | **`1.0`** | — |
| [`ml-project-starter/compare_models.py`](ml-project-starter/compare_models.py) | `students_raw.csv` | 80/20 (24/6) | `DecisionTreeClassifier` | Accuracy | **`1.0`** | — |
| [`ml-project-starter/compare_models.py`](ml-project-starter/compare_models.py) | `students_raw.csv` | 80/20 (24/6) | `RandomForestClassifier` | Accuracy | **`1.0`** | — |
| [`ml-project-starter/compare_models.py`](ml-project-starter/compare_models.py) | `students_raw.csv` | 80/20 (24/6) | `KNeighborsClassifier (k=5)` | Accuracy | **`1.0`** | — |
| [`torch-experiment/train_torch.py`](torch-experiment/train_torch.py) | `students_raw.csv` | 80/20 (24/6) | PyTorch `nn.Sequential` (100 epochs) | Accuracy | **`1.0`** | `0` (prob: `0.017`) |
| [`regression-projects/exam_score_regression.py`](regression-projects/exam_score_regression.py) | `exam_scores.csv` | 80/20 (32/8) | `LinearRegression` | MAE / RMSE / R² | **`0.866` / `1.032` / `0.994`** | `71.6 / 100` |
| [`regression-projects/house_rent_regression.py`](regression-projects/house_rent_regression.py) | `house_rents.csv` | 80/20 (32/8) | `LinearRegression` | MAE / RMSE / R² | **`INR 2,746.68` / `INR 3,265.94` / `0.939`** | `INR 20,182/mo` |

*(Before switching to the leakage-free `Pipeline`, an earlier `DecisionTreeClassifier` run on `students_raw.csv` with a 70/30 split scored `0.89` on 9 held-out rows.)*

### Final Model Choice

- **Selected baseline:** `LogisticRegression(max_iter=1000)` inside a scikit-learn `Pipeline` ([`ml-project-starter/train.py`](ml-project-starter/train.py)).
- **Why:** All models tied at `1.0` on the small 30-row synthetic dataset, so the simplest interpretable baseline is kept until evaluated on a larger, noisier real dataset.

## Detailed Test Outputs

### 1. Root Starter (`python train.py`)

```text
Dataset size: 30 rows (21 train, 9 test)
Test Accuracy: 1.00

Confusion Matrix:
[[5 0]
 [0 4]]

Classification Report:
                 precision    recall  f1-score   support

 needs help (0)       1.00      1.00      1.00         5
likely okay (1)       1.00      1.00      1.00         4

       accuracy                           1.00         9
      macro avg       1.00      1.00      1.00         9
   weighted avg       1.00      1.00      1.00         9

New student prediction ({'hours_studied': 3, 'classes_attended': 5}): 0 (needs help)
```

### 2. Leakage-Free Pipeline (`python ml-project-starter/train.py`)

```text
Column names: ['hours_studied', 'classes_attended', 'study_mode', 'status_text', 'needs_help_status']
Split: 80% train (24 rows), 20% test (6 rows), random_state=42
Metric: accuracy
Test accuracy: 1.0
New student prediction: 0
```

### 3. Model Family Comparison (`python ml-project-starter/compare_models.py`)

```text
Split: 80% train (24 rows), 20% test (6 rows), random_state=42
Metric: accuracy

LogisticRegression (baseline)                    -> Test accuracy: 1.0
DecisionTreeClassifier (interpretable rules)     -> Test accuracy: 1.0
RandomForestClassifier (ensemble)                -> Test accuracy: 1.0
KNeighborsClassifier (similar rows)              -> Test accuracy: 1.0
```

### 4. PyTorch Experiment (`python torch-experiment/train_torch.py`)

```text
Epoch   1/100 - Train Loss: 0.6767
Epoch  50/100 - Train Loss: 0.0004
Epoch 100/100 - Train Loss: 0.0002

Split: 80% train (24 rows), 20% test (6 rows), random_state=42
Metric: accuracy
Test accuracy: 1.0
New student prediction: 0 (probability: 0.017)
```

### 5. Exam Score Regression (`python regression-projects/exam_score_regression.py`)

```text
Project: Exam Score Predictor (Regression)
Dataset: 40 rows (32 train, 8 test), random_state=42
Features: ['hours_studied', 'classes_attended', 'assignments_pct', 'sleep_hours']
Target: exam_score
MAE:  0.866 points
RMSE: 1.032 points
R2:   0.994
Sample prediction ({'hours_studied': 5.0, 'classes_attended': 8.0, 'assignments_pct': 78.0, 'sleep_hours': 7.0}): 71.6 / 100
```

### 6. House Rent Regression (`python regression-projects/house_rent_regression.py`)

```text
Project: House Rent Predictor (Regression)
Dataset: 40 rows (32 train, 8 test), random_state=42
Numeric features: ['area_sqft', 'bedrooms', 'distance_km']
Categorical features: ['city_tier']
Target: monthly_rent_inr
MAE:  INR 2,746.68
RMSE: INR 3,265.94
R2:   0.939
Sample prediction ({'area_sqft': 1000, 'bedrooms': 2, 'distance_km': 5.0, 'city_tier': 'tier2'}): INR 20,182/month
```

## Setup & How to Run

### Prerequisites

- **Python:** 3.12+ (tested with `Python 3.12.7`)
- **Git**

### 1. Clone the repository and enter the project folder

```bash
git clone https://github.com/DataNitics/student-placement-predictor.git
cd student-placement-predictor
```

### 2. Create and activate a virtual environment (recommended)

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install main dependencies (`scikit-learn` & `pandas`)

```bash
pip install -r requirements.txt
```

### 4. Run the main scikit-learn scripts (from the repo root)

```bash
# Root starter script (DecisionTreeClassifier on data/students.csv)
python train.py

# Leakage-free pipeline (LogisticRegression on ml-project-starter/data/students_raw.csv)
python ml-project-starter/train.py

# Compare 4 classification model families on the same split
python ml-project-starter/compare_models.py
```

### 5. Run the PyTorch experiment (optional)

```bash
cd torch-experiment
pip install -r requirements.txt
python train_torch.py
cd ..
```

*(Note: `torch-experiment/requirements.txt` pins `torch==2.15.0+cpu`; if your pip index does not resolve `+cpu` automatically, install CPU PyTorch from `https://download.pytorch.org/whl/cpu`.)*
