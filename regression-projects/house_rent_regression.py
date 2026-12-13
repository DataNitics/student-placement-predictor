from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# [LOAD] Load synthetic house rent regression dataset
data_path = Path(__file__).parent / "data" / "house_rents.csv"
df = pd.read_csv(data_path)

# [X/y] Mixed numeric + categorical features -> continuous target (monthly_rent_inr)
TARGET_COLUMN = "monthly_rent_inr"
NUMERIC_FEATURES = ["area_sqft", "bedrooms", "distance_km"]
CATEGORICAL_FEATURES = ["city_tier"]

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET_COLUMN]

# [SPLIT] 80% train / 20% test, fixed random_state for reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# [MODEL] Leakage-free Pipeline (fits scaler and encoder on X_train only)
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression()),
])

# [FIT] Train on training split only
pipeline.fit(X_train, y_train)

# [PREDICT] Predict monthly rent on held-out test split
y_pred = pipeline.predict(X_test)

# [METRIC] Regression metrics: MAE, RMSE, R^2
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Project: House Rent Predictor (Regression)")
print(f"Dataset: {len(df)} rows ({len(X_train)} train, {len(X_test)} test), random_state=42")
print(f"Numeric features: {NUMERIC_FEATURES}")
print(f"Categorical features: {CATEGORICAL_FEATURES}")
print(f"Target: {TARGET_COLUMN}")
print(f"MAE:  INR {mae:,.2f}")
print(f"RMSE: INR {rmse:,.2f}")
print(f"R2:   {r2:.3f}")

# Sample prediction for a new listing
sample = pd.DataFrame(
    [{"area_sqft": 1000, "bedrooms": 2, "distance_km": 5.0, "city_tier": "tier2"}]
)
predicted_rent = pipeline.predict(sample)[0]
print(f"Sample prediction ({sample.iloc[0].to_dict()}): INR {predicted_rent:,.0f}/month")
