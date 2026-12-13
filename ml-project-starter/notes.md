# Project Notes & Problem Card

## 1. The 30-Second Pitch

> "My model looks at a student's study habits and attendance before exams and predicts whether they are likely okay or need extra help early enough for someone to step in."

## 2. Chosen Dataset

- **Dataset:** [`../data/students.csv`](../data/students.csv) (local synthetic starter CSV, 30 rows)
- **Visible target column:** `needs_help_status` (`0` = needs help, `1` = likely okay)
- **Status:** Accessible locally and easy to inspect in any spreadsheet or `pandas`. (Can later be upgraded to a verified public dataset such as the UCI Student Performance dataset if desired.)

## 3. Problem Structure

- **Rows:** Each row is one **student**.
- **Inputs (features available before prediction time):**
  - `hours_studied`
  - `classes_attended`
  - `assignments_completed` *(planned column to add when upgrading the dataset)*
- **Target (label):** `needs_help_status` (`0` = needs help, `1` = likely okay)
- **Problem type:** **Binary classification** (target is a category, not a number)

## 4. Feasibility & Rejection Check

- [x] Target column (`needs_help_status`) is directly visible in the CSV.
- [x] Inputs do not require private, hidden, or post-exam data (no data leakage).
- [x] Data is accessible and verifiable locally without special permissions.
- **Decision:** **Accepted** (do not reject).

---

## 5. Problem Card (Ready for GitHub README)

```markdown
## Problem Card

- **Goal:** Predict whether a student needs extra academic help (`0`) or is likely okay (`1`) before exams using study and attendance signals.
- **Dataset:** `data/students.csv` (30-row synthetic starter CSV; swap link when moving to a public dataset).
- **Rows:** One student per row.
- **Inputs:** `hours_studied`, `classes_attended` *(planned: `assignments_completed`)*.
- **Target:** `needs_help_status` (`0` = needs help, `1` = likely okay).
- **Problem Type:** Binary classification.
- **Data Check:** All inputs are available before prediction time and the target is directly visible in the file.
```
