# ML Project Starter

This model predicts whether a student **needs help (`0`)** or is **likely okay (`1`)** before exams using study hours, class attendance, and study mode.

## Dataset

- **Source:** [`data/students_raw.csv`](data/students_raw.csv) (30-row synthetic starter CSV created for practice).
- **Rows:** One student per row.
- **Features (`X`):** `hours_studied`, `classes_attended`, `study_mode` (dropped leakage column `status_text` and target `needs_help_status`).
- **Target (`y`):** `needs_help_status` (`0` = needs help, `1` = likely okay).

## Model Choice

- **Task:** Classification. The label (`needs_help_status`) predicts whether a student needs help (`0`) or is likely okay (`1`).
- **Baseline:** `LogisticRegression(max_iter=1000)`, because it is a simple classification model and easy to compare.
- **Second model:** `RandomForestClassifier(random_state=42)`, because the dataset is tabular and may have non-linear patterns.
- **Comparison:** Both models were trained and evaluated on the **same split** in [`compare_models.py`](compare_models.py) (`80% train / 20% test`, `random_state=42`, `stratify=y`), both scoring `1.0` accuracy.
- **Final model used:** `LogisticRegression` (kept in [`train.py`](train.py)), because it tied `RandomForestClassifier` on the current small synthetic dataset, so the simpler baseline is preferred until tested on real, noisier data.

## Model Flow

[`train.py`](train.py) follows a 7-step leakage-free flow:

1. **Load:** Reads `data/students_raw.csv` into a pandas DataFrame.
2. **X/y:** Sets `y = df["needs_help_status"]` and builds `X` by dropping the label, leakage (`status_text`), and ID (`student_id`) columns.
3. **Split:** Runs `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` before any preprocessing.
4. **Model:** Builds a `Pipeline` combining `ColumnTransformer` (median imputation + `StandardScaler` for numbers, `"unknown"` imputation + `OneHotEncoder` for categories) with `LogisticRegression(max_iter=1000)`.
5. **Fit:** Calls `pipeline.fit(X_train, y_train)` using **training data only**.
6. **Predict:** Calls `y_pred = pipeline.predict(X_test)` on unseen test features.
7. **Metric:** Calls `accuracy_score(y_test, y_pred)` to compare true test labels with predictions.

## Evaluation Result

- **Model:** `Pipeline` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder` + `LogisticRegression(max_iter=1000)`)
- **Dataset split:** 80% train (24 rows), 20% test (6 rows), `random_state=42`, `stratify=y`.
- **Metric:** accuracy.
- **Test accuracy:** `1.0`.

```text
Column names: ['hours_studied', 'classes_attended', 'study_mode', 'status_text', 'needs_help_status']
Split: 80% train (24 rows), 20% test (6 rows), random_state=42
Metric: accuracy
Test accuracy: 1.0
New student prediction: 0
```

> Note: Because this is a small, synthetic, easily separable dataset with only 6 held-out test rows, treat `1.0` as confirmation that the leakage-free pipeline works—not as proof of real-world accuracy.

## How to Run

```bash
pip install -r requirements.txt
python train.py
```

To compare multiple classification model families on the same split:

```bash
python compare_models.py
```
