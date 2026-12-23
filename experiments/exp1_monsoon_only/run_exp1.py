"""
Experiment 1: Monsoon-Only Dataset (April to October)
Reduces winter dry days that overpower flood days, focusing model attention on flood season dynamics.
"""
import os, sys, json, joblib, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
import pandas as pd, numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
import lightgbm as lgb
from src.config import ERA5_FEATURES_FILE
from src.model_trainer import FEATURE_COLUMNS, TARGET_COL

EXP_DIR = Path(__file__).resolve().parent
MODELS_DIR = EXP_DIR / 'models'
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def run():
    print("=" * 80)
    print("EXPERIMENT 1: MONSOON-ONLY DATASET (APRIL TO OCTOBER)")
    print("=" * 80)
    
    df = pd.read_csv(ERA5_FEATURES_FILE, low_memory=False)
    avail_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    df[avail_cols] = df[avail_cols].fillna(df[avail_cols].median())
    
    # Filter only months 4 to 10 (April - October)
    df_monsoon = df[df['month'].between(4, 10)].copy()
    
    # Onset samples only (prior day was dry)
    onset_features = [c for c in avail_cols if 'flood_lag' not in c]
    
    train_mask = (df_monsoon['year'] >= 2000) & (df_monsoon['year'] <= 2017) & (df_monsoon['flood_lag_1d'] == 0)
    test_mask = (df_monsoon['year'] >= 2018) & (df_monsoon['year'] <= 2023) & (df_monsoon['flood_lag_1d'] == 0)
    
    X_train = df_monsoon.loc[train_mask, onset_features]
    y_train = df_monsoon.loc[train_mask, TARGET_COL]
    
    X_test = df_monsoon.loc[test_mask, onset_features]
    y_test = df_monsoon.loc[test_mask, TARGET_COL]
    
    print(f"Train samples (2000–2017 Monsoon Onsets): {len(X_train):,} | Floods: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
    print(f"Test samples (2018–2023 Monsoon Onsets) : {len(X_test):,} | Floods: {y_test.sum()} ({y_test.mean()*100:.2f}%)")
    
    scale_pos = (len(y_train) - y_train.sum()) / max(1, y_train.sum())
    
    model = lgb.LGBMClassifier(
        n_estimators=350,
        learning_rate=0.03,
        max_depth=6,
        num_leaves=31,
        scale_pos_weight=scale_pos,
        random_state=42,
        verbosity=-1,
        n_jobs=4
    )
    
    print("\nTraining LightGBM on Monsoon Onset dataset...")
    model.fit(X_train, y_train)
    joblib.dump(model, MODELS_DIR / 'onset_alarm_calibrated.joblib')
    
    probs = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, probs)
    pr = average_precision_score(y_test, probs)
    
    print(f"\n[Exp 1 Test Results] ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")
    
    results = {
        'experiment': 'exp1_monsoon_only',
        'description': 'Dataset restricted to April–October (months 4–10) with full feature set',
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'test_floods': int(y_test.sum()),
        'test_dry': int((1 - y_test).sum()),
        'roc_auc': round(float(roc), 4),
        'pr_auc': round(float(pr), 4),
        'thresholds': {}
    }
    
    for th in [0.50, 0.40, 0.35, 0.30, 0.20, 0.10]:
        preds = (probs >= th).astype(int)
        cm = confusion_matrix(y_test, preds)
        tn, fp, fn, tp = cm.ravel()
        prec = precision_score(y_test, preds, zero_division=0) * 100
        rec = recall_score(y_test, preds, zero_division=0) * 100
        f1 = f1_score(y_test, preds, zero_division=0)
        acc = accuracy_score(y_test, preds) * 100
        far = fp / (fp + tn) * 100
        
        results['thresholds'][str(th)] = {
            'tp': int(tp), 'fn': int(fn), 'fp': int(fp), 'tn': int(tn),
            'recall': round(rec, 2), 'precision': round(prec, 2),
            'f1': round(f1, 4), 'accuracy': round(acc, 2), 'far': round(far, 2)
        }
        print(f"Th: {th:.2f} | Caught: {tp:3d}/{tp+fn} ({rec:5.1f}%) | False Alarms: {fp:5d}/{tn+fp} ({far:5.2f}%) | Acc: {acc:5.2f}% | Prec: {prec:5.2f}%")
        
    with open(EXP_DIR / 'metrics_summary.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved metrics summary to {EXP_DIR / 'metrics_summary.json'}")
    return results

if __name__ == '__main__':
    run()
