import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load dataset
df = pd.read_csv("data/students.csv")

# Feature columns and label column
FEATURE_COLUMNS = ["hours_studied", "classes_attended"]
LABEL_COLUMN = "needs_help_status"

X = df[FEATURE_COLUMNS]
y = df[LABEL_COLUMN]

# Honest evaluation: split into training and held-out test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train scikit-learn model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluate on unseen test data
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Dataset size: {len(df)} rows ({len(X_train)} train, {len(X_test)} test)")
print(f"Test Accuracy: {accuracy:.2f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(
    classification_report(
        y_test, y_pred, target_names=["needs help (0)", "likely okay (1)"]
    )
)

# Predict for a new student
new_student = pd.DataFrame([[3, 5]], columns=FEATURE_COLUMNS)
prediction = model.predict(new_student)[0]
label_text = "likely okay" if prediction == 1 else "needs help"
print(f"New student prediction ({new_student.iloc[0].to_dict()}): {prediction} ({label_text})")
