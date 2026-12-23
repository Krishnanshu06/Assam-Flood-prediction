import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv("Northeast Dataset.csv")

print("Dataset Shape:", df.shape)

df["Flood_Class"] = (df["Flood Occurance"] * 10).round().astype(int)

print("\nClasses Present:")
print(sorted(df["Flood_Class"].unique()))

# Drop YEAR and original target
X = df.drop(columns=["Flood Occurance", "Flood_Class"])
y = df["Flood_Class"]

# Train/Test Split , 20/80 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

rf = RandomForestClassifier(random_state=42)

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

# Grid Search
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=2
)

print("\nRunning Grid Search...\n")
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\n==============================")
print("Best Parameters")
print("==============================")
print(grid_search.best_params_)

# Predictions
y_pred = best_model.predict(X_test)

# Accuracy
train_acc = best_model.score(X_train, y_train)
test_acc = accuracy_score(y_test, y_pred)

print("\n==============================")
print("Training Accuracy")
print("==============================")
print(f"{train_acc:.4f}")

print("\n==============================")
print("Testing Accuracy")
print("==============================")
print(f"{test_acc:.4f}")

print("\n==============================")
print("Best Cross Validation Accuracy")
print("==============================")
print(f"{grid_search.best_score_:.4f}")

# # Confusion Matrix
# print("\n==============================")
# print("Confusion Matrix")
# print("==============================")
# print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\n==============================")
print("Classification Report")
print("==============================")
print(classification_report(y_test, y_pred))









# Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n==============================")
print("Feature Importance")
print("==============================")
print(importance)


# ==============================
# Training Accuracy
# ==============================
# 1.0000

# ==============================
# Testing Accuracy
# ==============================
# 0.7334