from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Load and separate X / y
data_path = Path(__file__).parent / "data" / "students_raw.csv"
df = pd.read_csv(data_path)

TARGET_COLUMN = "needs_help_status"
LEAKAGE_COLUMNS = ["status_text"]
ID_COLUMNS = ["student_id"]

y = df[TARGET_COLUMN]
X = df.drop(columns=[TARGET_COLUMN] + LEAKAGE_COLUMNS + ID_COLUMNS, errors="ignore")

# Split FIRST to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numeric_features = ["hours_studied", "classes_attended"]
categorical_features = ["study_mode"]

preprocessor = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        numeric_features,
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]),
        categorical_features,
    ),
])

# Classification model families (LinearRegression is skipped because the label is a category)
models = {
    "LogisticRegression (baseline)": LogisticRegression(max_iter=1000),
    "DecisionTreeClassifier (interpretable rules)": DecisionTreeClassifier(random_state=42),
    "RandomForestClassifier (ensemble)": RandomForestClassifier(random_state=42),
    "KNeighborsClassifier (similar rows)": KNeighborsClassifier(n_neighbors=5),
}

print(f"Split: 80% train ({len(X_train)} rows), 20% test ({len(X_test)} rows), random_state=42")
print("Metric: accuracy\n")

for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    score = accuracy_score(y_test, preds)
    print(f"{name:<48} -> Test accuracy: {round(score, 3)}")
