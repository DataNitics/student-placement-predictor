# Tiny ML Shape — Student Status Classifier

This small practice project predicts whether a student **needs help (`0`)** or is **likely okay (`1`)** based on their study hours and class attendance.

## Dataset Source

The dataset at [`data/students.csv`](data/students.csv) is a **synthetic CSV created manually for this repository** (30 rows: 15 labeled `0`, 15 labeled `1`). It expands the tiny 4-row example so the model can be evaluated on a separate train/test split.

Because this is a small, synthetic, and easily separable dataset, treat the results as a check that the ML pipeline runs—**not** as proof of real-world prediction accuracy.

## Features and Label

| Column | Role | Description |
| --- | --- | --- |
| `hours_studied` | Feature | Weekly hours spent studying |
| `classes_attended` | Feature | Number of classes attended |
| `needs_help_status` | Label | Target class: `0` = needs help, `1` = likely okay |

## Training & Evaluation Code

[`train.py`](train.py):
1. Loads `data/students.csv` with `pandas`.
2. Splits the data into training (21 rows) and held-out test (9 rows) sets using `train_test_split(..., test_size=0.3, random_state=42, stratify=y)`.
3. Trains a scikit-learn `DecisionTreeClassifier(random_state=42)` on the training split.
4. Prints test-set evaluation metrics (accuracy, confusion matrix, and classification report).
5. Prints a prediction for a sample new student (`hours_studied=3`, `classes_attended=5`).

## How to Run

```bash
pip install -r requirements.txt
python train.py
```

## Example Output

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
