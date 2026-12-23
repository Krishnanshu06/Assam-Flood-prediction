"""
Evaluate Baseline Model 2 (New Flood Onset Detector)
"""
import os, sys, json, joblib, pandas as pd, numpy as np
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from src.config import ERA5_FEATURES_FILE
from src.model_trainer import FEATURE_COLUMNS, TARGET_COL

BASE_DIR = Path(__file__).resolve().parent

def evaluate():
    df = pd.read_csv(ERA5_FEATURES_FILE, low_memory=False)
    avail_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    df[avail_cols] = df[avail_cols].fillna(df[avail_cols].median())

    test_df = df[(df['year'] >= 2018) & (df['year'] <= 2023)].copy()
    onset_mask = (test_df['flood_lag_1d'] == 0)
    test_onset = test_df[onset_mask]
    y_onset = test_onset[TARGET_COL]

    on_features = [c for c in avail_cols if 'flood_lag' not in c]
    X_onset = test_onset[on_features]

    model = joblib.load(BASE_DIR / 'models' / 'onset_alarm_calibrated.joblib')
    probs = model.predict_proba(X_onset)[:, 1]

    roc = roc_auc_score(y_onset, probs)
    pr = average_precision_score(y_onset, probs)

    print(f"=== BASELINE MODEL 2 (FULL YEAR DATASET) ===")
    print(f"Total Test Samples: {len(test_onset)} | Floods: {int(y_onset.sum())} | Dry: {int((1-y_onset).sum())}")
    print(f"ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}\n")

    for th in [0.50, 0.40, 0.35, 0.30, 0.20, 0.10]:
        preds = (probs >= th).astype(int)
        cm = confusion_matrix(y_onset, preds)
        tn, fp, fn, tp = cm.ravel()
        prec = precision_score(y_onset, preds, zero_division=0) * 100
        rec = recall_score(y_onset, preds, zero_division=0) * 100
        acc = accuracy_score(y_onset, preds) * 100
        far = fp / (fp + tn) * 100
        print(f"Th: {th:.2f} | Caught: {tp:3d}/{tp+fn} ({rec:5.1f}%) | False Alarms: {fp:5d} ({far:5.2f}%) | Acc: {acc:5.2f}%")

if __name__ == '__main__':
    evaluate()
