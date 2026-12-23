import os
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load Dataset
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(SCRIPT_DIR, "Northeast Dataset.csv")
df = pd.read_csv(dataset_path)

print("Dataset Shape:", df.shape)

# 2. Target Variable and Feature Selection
df["Flood_Class"] = (df["Flood Occurance"] * 10).round().astype(int)
X = df.drop(columns=["Flood Occurance", "Flood_Class", "YEAR"])
y = df["Flood_Class"]

print(f"Features ({len(X.columns)}): {list(X.columns)}")

# 3. Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Model Training - Random Forest
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# 5. Evaluation
y_train_pred = rf.predict(X_train)
y_test_pred = rf.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)
conf_matrix = confusion_matrix(y_test, y_test_pred)
class_report = classification_report(y_test, y_test_pred, zero_division=0)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\n==============================")
print("Random Forest Training Accuracy:", f"{train_acc:.4f}")
print("Random Forest Testing Accuracy :", f"{test_acc:.4f}")
print("==============================")
print("Confusion Matrix:\n", conf_matrix)
print("\nClassification Report:\n", class_report)
print("\nFeature Importance:\n", importance.to_string(index=False))

# 6. Save Stats
output_txt_path = os.path.join(SCRIPT_DIR, "experiment_results.txt")
result_text = f"""
{"=" * 70}
Model               : Random Forest (Balanced + Regularized + Engineered)
Timestamp           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Parameters          : n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2, class_weight='balanced', random_state=42
Training Accuracy   : {train_acc:.4f}
Testing Accuracy    : {test_acc:.4f}
{"=" * 70}

Confusion Matrix:
{conf_matrix}

Classification Report:
{class_report}

Feature Importance:
{importance.to_string(index=False)}
"""

with open(output_txt_path, "a") as f:
    f.write(result_text)

print(f"\nResults appended to: {output_txt_path}")
