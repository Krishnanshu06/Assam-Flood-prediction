import os
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load Dataset
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
possible_paths = [
    os.path.join(SCRIPT_DIR, "Northeast Dataset.csv"),
    os.path.join(SCRIPT_DIR, "..", "Northeast Dataset.csv"),
    "Northeast Dataset.csv",
    "../Northeast Dataset.csv"
]
dataset_path = next((p for p in possible_paths if os.path.exists(p)), "Northeast Dataset.csv")

df = pd.read_csv(dataset_path)
print("Dataset Shape:", df.shape)

# 2. Target Variable and Feature Selection
df["Flood_Class"] = (df["Flood Occurance"] * 10).round().astype(int)
print("\nClasses Present:")
print(sorted(df["Flood_Class"].unique()))

X = df.drop(columns=["Flood Occurance", "Flood_Class", "YEAR"])
y = df["Flood_Class"]

# 3. Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# 4. Feature Scaling (essential for SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Model Training - Support Vector Machine (SVC) with Class Weight Balanced
svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=42)

print("\nTraining Support Vector Machine (SVC - RBF Kernel with class_weight='balanced')...")
svm.fit(X_train_scaled, y_train)

# 6. Evaluation
y_train_pred = svm.predict(X_train_scaled)
y_test_pred = svm.predict(X_test_scaled)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)
conf_matrix = confusion_matrix(y_test, y_test_pred)
class_report = classification_report(y_test, y_test_pred, zero_division=0)

print("\n==============================")
print("Training Accuracy")
print("==============================")
print(f"{train_acc:.4f}")

print("\n==============================")
print("Testing Accuracy")
print("==============================")
print(f"{test_acc:.4f}")

print("\n==============================")
print("Confusion Matrix")
print("==============================")
print(conf_matrix)

print("\n==============================")
print("Classification Report")
print("==============================")
print(class_report)

# 7. Save Stats to Text File
output_txt_path = os.path.join(SCRIPT_DIR, "experiment_results.txt")

result_text = f"""
{"=" * 70}
Model               : Support Vector Machine (SVC with class_weight='balanced')
Timestamp           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Parameters          : kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=42
Feature Scaling     : StandardScaler
Training Accuracy   : {train_acc:.4f}
Testing Accuracy    : {test_acc:.4f}
{"=" * 70}

Confusion Matrix:
{conf_matrix}

Classification Report:
{class_report}
"""

with open(output_txt_path, "a") as f:
    f.write(result_text)

print(f"\nResults appended to: {output_txt_path}")
