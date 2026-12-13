from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# [LOAD] Load the dataset
data_path = Path(__file__).parent / "data" / "students_raw.csv"
df = pd.read_csv(data_path)
print("Column names:", list(df.columns))

# [X/y] Separate target (y) and raw features (X) — drop label, leakage, and ID columns
TARGET_COLUMN = "needs_help_status"
LEAKAGE_COLUMNS = ["status_text"]
ID_COLUMNS = ["student_id"]

y = df[TARGET_COLUMN]
X = df.drop(columns=[TARGET_COLUMN] + LEAKAGE_COLUMNS + ID_COLUMNS, errors="ignore")

# [SPLIT] Split FIRST to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)
print(f"Split: 80% train ({len(X_train)} rows), 20% test ({len(X_test)} rows), random_state=42")

# [MODEL] Build a leakage-free Pipeline (fits imputers, scaler, and encoder on X_train only)
numeric_features = ["hours_studied", "classes_attended"]
categorical_features = ["study_mode"]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000)),
])

# [FIT] Fit on training data ONLY (X_train, y_train)
pipeline.fit(X_train, y_train)

# [PREDICT] Predict on held-out test features (X_test)
y_pred = pipeline.predict(X_test)

# [METRIC] Compare true test labels (y_test) with predicted labels (y_pred)
score = accuracy_score(y_test, y_pred)
print("Metric: accuracy")
print("Test accuracy:", round(score, 3))

# Sample prediction for a new student (raw format — pipeline handles preprocessing)
new_student = pd.DataFrame(
    [{"hours_studied": 3, "classes_attended": 5, "study_mode": "solo"}]
)
prediction = pipeline.predict(new_student)[0]
print("New student prediction:", prediction)
