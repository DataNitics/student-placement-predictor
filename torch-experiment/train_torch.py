from pathlib import Path

import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

# Reproducibility
torch.manual_seed(42)

# [LOAD] Load the same starter dataset
data_path = Path(__file__).parent.parent / "ml-project-starter" / "data" / "students_raw.csv"
df = pd.read_csv(data_path)

# [X/y] Drop label, leakage, and ID columns
TARGET_COLUMN = "needs_help_status"
LEAKAGE_COLUMNS = ["status_text"]
ID_COLUMNS = ["student_id"]

y = df[TARGET_COLUMN].to_numpy(dtype="float32")
X = df.drop(columns=[TARGET_COLUMN] + LEAKAGE_COLUMNS + ID_COLUMNS, errors="ignore")

# [SPLIT] Same 80/20 stratified split as ml-project-starter/train.py
X_train_raw, X_test_raw, y_train_np, y_test_np = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Fit preprocessing on X_train ONLY (no data leakage)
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
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]),
        categorical_features,
    ),
])

X_train = torch.tensor(preprocessor.fit_transform(X_train_raw), dtype=torch.float32)
X_test = torch.tensor(preprocessor.transform(X_test_raw), dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(1)

# [MODEL] Simple PyTorch binary classifier
input_dim = X_train.shape[1]
model = nn.Sequential(
    nn.Linear(input_dim, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
    nn.Sigmoid(),
)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

# [FIT] Train on X_train / y_train only
EPOCHS = 100
for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    if epoch in {1, 50, 100}:
        print(f"Epoch {epoch:3d}/{EPOCHS} - Train Loss: {loss.item():.4f}")

# [PREDICT] Evaluate on unseen X_test
model.eval()
with torch.no_grad():
    probs = model(X_test).squeeze(1)
    y_pred = (probs >= 0.5).int().numpy()

# [METRIC] Compare y_test with y_pred
score = accuracy_score(y_test_np.astype(int), y_pred)
print(f"\nSplit: 80% train ({len(X_train_raw)} rows), 20% test ({len(X_test_raw)} rows), random_state=42")
print("Metric: accuracy")
print("Test accuracy:", round(score, 3))

# Sample prediction for a new student
new_student = pd.DataFrame(
    [{"hours_studied": 3, "classes_attended": 5, "study_mode": "solo"}]
)
new_tensor = torch.tensor(preprocessor.transform(new_student), dtype=torch.float32)
with torch.no_grad():
    new_prob = model(new_tensor).item()
    new_pred = int(new_prob >= 0.5)
print(f"New student prediction: {new_pred} (probability: {new_prob:.3f})")
