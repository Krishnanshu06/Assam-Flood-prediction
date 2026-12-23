"""
Experiment 3: Selected Features on Monsoon-Only Dataset (April–October)
Combines clean, physics-driven feature selection (29 features) with the monsoon season focus (months 4–10).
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
    # Precipitation & cumulative lags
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
    # Tributary inflow & sub-basin routing
    'tributary_inflow_lag1',
    'tributary_inflow_cum7',
    'tributary_inflow_cum14',
    # Spatial neighbor status
    'upstream_neighbor_flooded_yesterday',
    # River capacity & stage proxies
    'river_stage_proxy',
    'bankfull_capacity_ratio',
    'channel_overflow_trigger',
    'upstream_total_runoff_inflow_7d',
    'upstream_snowmelt_cum_14d',
    # Soil saturation & moisture
    'soil_saturation_ratio',
    'soil_moisture_mean',
    'soil_moisture_layer_1',
    'runoff_excess_potential',
    # Topography
    'elevation_m',
    'slope_deg',
    'dist_to_brahmaputra_km',
    'twi_index',
    # Convective storm intensity
    'convective_cloudburst_potential',
]

def run():
    print("=" * 80)
    print("EXPERIMENT 3: SELECTED FEATURES ON MONSOON-ONLY DATASET (APRIL–OCTOBER)")
    print("=" * 80)
    
    df = pd.read_csv(ERA5_FEATURES_FILE, low_memory=False)
    avail_cols = [c for c in SELECTED_FEATURES if c in df.columns]
    df[avail_cols] = df[avail_cols].fillna(df[avail_cols].median())
    
    # Filter only months 4 to 10
    df_monsoon = df[df['month'].between(4, 10)].copy()
    
    train_mask = (df_monsoon['year'] >= 2000) & (df_monsoon['year'] <= 2017) & (df_monsoon['flood_lag_1d'] == 0)
    test_mask = (df_monsoon['year'] >= 2018) & (df_monsoon['year'] <= 2023) & (df_monsoon['flood_lag_1d'] == 0)
    
    X_train = df_monsoon.loc[train_mask, avail_cols]
    y_train = df_monsoon.loc[train_mask, TARGET_COL]
    
    X_test = df_monsoon.loc[test_mask, avail_cols]
    y_test = df_monsoon.loc[test_mask, TARGET_COL]
    
    print(f"Features count: {len(avail_cols)}")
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
    
    print("\nTraining LightGBM on Monsoon + Selected Features...")
    model.fit(X_train, y_train)
    joblib.dump(model, MODELS_DIR / 'onset_alarm_calibrated.joblib')
    
    probs = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, probs)
    pr = average_precision_score(y_test, probs)
    
    print(f"\n[Exp 3 Test Results] ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")
    
    results = {
        'experiment': 'exp3_selected_features_monsoon',
        'description': 'Selected 29 features on April–October (months 4–10) monsoon dataset',
        'selected_features': avail_cols,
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
