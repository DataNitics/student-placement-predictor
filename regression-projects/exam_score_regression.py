from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# [LOAD] Load synthetic exam score regression dataset
data_path = Path(__file__).parent / "data" / "exam_scores.csv"
df = pd.read_csv(data_path)

# [X/y] Numeric features -> continuous target (exam_score)
TARGET_COLUMN = "exam_score"
FEATURE_COLUMNS = ["hours_studied", "classes_attended", "assignments_pct", "sleep_hours"]

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

# [SPLIT] 80% train / 20% test, fixed random_state for reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# [MODEL] Leakage-free Pipeline (scaler fits on X_train only)
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression()),
])

# [FIT] Train on training split only
pipeline.fit(X_train, y_train)

# [PREDICT] Predict continuous exam scores on held-out test split
y_pred = pipeline.predict(X_test)

# [METRIC] Regression metrics: MAE, RMSE, R^2
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Project: Exam Score Predictor (Regression)")
print(f"Dataset: {len(df)} rows ({len(X_train)} train, {len(X_test)} test), random_state=42")
print(f"Features: {FEATURE_COLUMNS}")
print(f"Target: {TARGET_COLUMN}")
print(f"MAE:  {mae:.3f} points")
print(f"RMSE: {rmse:.3f} points")
print(f"R2:   {r2:.3f}")

# Sample prediction for a new student
sample = pd.DataFrame(
    [{"hours_studied": 5.0, "classes_attended": 8, "assignments_pct": 78, "sleep_hours": 7.0}]
)
predicted_score = pipeline.predict(sample)[0]
print(f"Sample prediction ({sample.iloc[0].to_dict()}): {predicted_score:.1f} / 100")
