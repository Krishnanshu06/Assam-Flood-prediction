import os
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

def main():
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

    df["Flood_Class"] = (df["Flood Occurance"] * 10).round().astype(int)

    print("\nClasses Present:")
    print(sorted(df["Flood_Class"].unique()))

    # Drop YEAR and original target
    X = df.drop(columns=["Flood Occurance", "Flood_Class", "YEAR"])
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
        verbose=1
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
    best_cv_acc = grid_search.best_score_
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred, zero_division=0)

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
    print(f"{best_cv_acc:.4f}")

    print("\n==============================")
    print("Confusion Matrix")
    print("==============================")
    print(conf_matrix)

    print("\n==============================")
    print("Classification Report")
    print("==============================")
    print(class_report)

    # Feature Importance
    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": best_model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    print("\n==============================")
    print("Feature Importance")
    print("==============================")
    print(importance.to_string(index=False))

    # Save Stats to Text File
    output_dir = SCRIPT_DIR if os.path.basename(SCRIPT_DIR) == "classification" else os.path.join(SCRIPT_DIR, "classification")
    os.makedirs(output_dir, exist_ok=True)
    output_txt_path = os.path.join(output_dir, "classification_results.txt")

    result_text = f"""
{"=" * 70}
Model                   : Random Forest with Grid Search
Timestamp               : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Best Parameters         : {grid_search.best_params_}
Best CV Accuracy        : {best_cv_acc:.4f}
Training Accuracy       : {train_acc:.4f}
Testing Accuracy        : {test_acc:.4f}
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

if __name__ == "__main__":
    main()
