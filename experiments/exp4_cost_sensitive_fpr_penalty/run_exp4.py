"""
Experiment 4: Cost-Sensitive Learning with Hard Negative Mining to Suppress False Alarms
Specifically targets reducing False Positives (FP) by:
1. Calibrated scale_pos_weight (~12x instead of 100x) to prevent over-triggering
2. Hard negative sample weighting on heavy-rain-no-flood days (>25mm rain without inundation),
   forcing the model to distinguish true flood triggers from high-capacity absorption events.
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
from src.model_trainer import TARGET_COL

EXP_DIR = Path(__file__).resolve().parent
MODELS_DIR = EXP_DIR / 'models'
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_FEATURES = [
    'precipitation_mm',
    'rain_1d',
    'rain_2d',
    'rain_3d',
    'rain_5d',
    'rain_7d',
    'rain_14d',
    'rain_max_3d',
    'rain_max_7d',
    'rain_max_14d',
    'antecedent_precipitation_index',
    'tributary_inflow_lag1',
    'tributary_inflow_cum7',
    'tributary_inflow_cum14',
    'upstream_neighbor_flooded_yesterday',
    'river_stage_proxy',
    'bankfull_capacity_ratio',
    'channel_overflow_trigger',
    'upstream_total_runoff_inflow_7d',
    'upstream_snowmelt_cum_14d',
    'soil_saturation_ratio',
    'soil_moisture_mean',
    'soil_moisture_layer_1',
    'runoff_excess_potential',
    'elevation_m',
    'slope_deg',
    'dist_to_brahmaputra_km',
    'twi_index',
    'convective_cloudburst_potential',
]

def run():
    print("=" * 80)
    print("EXPERIMENT 4: COST-SENSITIVE HARD NEGATIVE MINING (FALSE ALARM SUPPRESSION)")
    print("=" * 80)
    
    df = pd.read_csv(ERA5_FEATURES_FILE, low_memory=False)
    avail_cols = [c for c in SELECTED_FEATURES if c in df.columns]
    df[avail_cols] = df[avail_cols].fillna(df[avail_cols].median())
    
    df_monsoon = df[df['month'].between(4, 10)].copy()
    
    train_mask = (df_monsoon['year'] >= 2000) & (df_monsoon['year'] <= 2017) & (df_monsoon['flood_lag_1d'] == 0)
    test_mask = (df_monsoon['year'] >= 2018) & (df_monsoon['year'] <= 2023) & (df_monsoon['flood_lag_1d'] == 0)
    
    X_train = df_monsoon.loc[train_mask, avail_cols].copy()
    y_train = df_monsoon.loc[train_mask, TARGET_COL].copy()
    
    X_test = df_monsoon.loc[test_mask, avail_cols].copy()
    y_test = df_monsoon.loc[test_mask, TARGET_COL].copy()
    
    # Construct Hard Negative Weights:
    # Give higher sample weight to dry days that experienced heavy rainfall (> 25mm) but didn't flood
    sample_weights = np.ones(len(X_train), dtype=float)
    hard_negatives = (y_train == 0) & (X_train['rain_3d'] > 25.0)
    sample_weights[hard_negatives] = 3.5  # Penalize false alarms during heavy rain days
    sample_weights[y_train == 1] = 12.0   # Positive class emphasis
    
    print(f"Train onsets: {len(X_train):,} | Hard negative samples: {hard_negatives.sum():,}")
    print(f"Test onsets : {len(X_test):,}  | Floods: {y_test.sum()} | Dry: {(y_test==0).sum()}")
    
    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=6,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        verbosity=-1,
        n_jobs=4
    )
    
    print("\nTraining LightGBM with Cost-Sensitive Hard Negative Weighting...")
    model.fit(X_train, y_train, sample_weight=sample_weights)
    joblib.dump(model, MODELS_DIR / 'onset_alarm_calibrated.joblib')
    
    probs = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, probs)
    pr = average_precision_score(y_test, probs)
    
    print(f"\n[Exp 4 Test Results] ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")
    
    results = {
        'experiment': 'exp4_cost_sensitive_fpr_penalty',
        'description': 'Monsoon dataset + 29 features + Hard negative sample weighting on high-rain dry days to slash false alarms',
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
