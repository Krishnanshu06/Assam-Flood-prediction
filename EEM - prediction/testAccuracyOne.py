import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. LOAD DATA

df = pd.read_csv("Northeast Dataset.csv")

print("Dataset Shape:", df.shape)

# 2. CREATE CLASS TARGET

df["Flood_Class"] = (
    df["Flood Occurance"] * 10
).round().astype(int)

print("\nClasses Present:")
print(sorted(df["Flood_Class"].unique()))

# 3. FEATURES AND TARGET

# Keep YEAR!
X = df.drop(columns=[
    "Flood Occurance",
    "Flood_Class"
])

y = df["Flood_Class"]

print("\nFeatures:")
print(X.columns.tolist())

# 4. IDENTIFY YEAR AND NUMERICAL FEATURES

categorical_features = ["YEAR"]

numerical_features = [
    col for col in X.columns
    if col != "YEAR"
]

# 5. TRAIN / TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# 6. PREPROCESSING

preprocessor = ColumnTransformer(
    transformers=[
        (
            "year",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# 7. RANDOM FOREST

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

# 8. PIPELINE

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf)
    ]
)

# 9. GRID SEARCH

param_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [10, 20, 30, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_features": ["sqrt", "log2"]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=2
)

print("\nRunning Grid Search...\n")

grid_search.fit(
    X_train,
    y_train
)

# 10. BEST MODEL

best_model = grid_search.best_estimator_

print("\n==============================")
print("Best Parameters")
print("==============================")

print(grid_search.best_params_)

# 11. PREDICTIONS

y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

# 12. ACCURACY

train_acc = accuracy_score(
    y_train,
    y_train_pred
)

test_acc = accuracy_score(
    y_test,
    y_test_pred
)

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

# 13. CONFUSION MATRIX

print("\n==============================")
print("Confusion Matrix")
print("==============================")

print(
    confusion_matrix(
        y_test,
        y_test_pred
    )
)

# 14. CLASSIFICATION REPORT

print("\n==============================")
print("Classification Report")
print("==============================")

print(
    classification_report(
        y_test,
        y_test_pred
    )
)


# ==============================
# Training Accuracy
# ==============================
# 1.0000

# ==============================
# Testing Accuracy
# ==============================
# 1.0000