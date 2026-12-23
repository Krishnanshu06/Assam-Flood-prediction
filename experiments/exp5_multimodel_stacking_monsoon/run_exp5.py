"""
Experiment 5: Multi-Model Stacking Ensemble (LightGBM + CatBoost + XGBoost) on Monsoon Onset
Combines the strengths of the three top gradient boosting frameworks:
- LightGBM (fast leaf-wise splits on hydrological continuous distributions)
- CatBoost (symmetric oblivious trees that prevent overfitting on rare floods)
- XGBoost (exact second-order Taylor expansion regularized splits)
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
import xgboost as xgb
from catboost import CatBoostClassifier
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
    print("EXPERIMENT 5: MULTI-MODEL ENSEMBLE (LIGHTGBM + CATBOOST + XGBOOST) ON MONSOON")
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
    
    scale_pos = (len(y_train) - y_train.sum()) / max(1, y_train.sum())
    
    print(f"Training on {len(X_train):,} monsoon onset days | Testing on {len(X_test):,} days...")
    
    # Model 1: LightGBM
    print("  -> Training LightGBM...")
    m_lgb = lgb.LGBMClassifier(
        n_estimators=350,
        learning_rate=0.03,
        max_depth=6,
        num_leaves=31,
        scale_pos_weight=scale_pos,
        random_state=42,
        verbosity=-1,
        n_jobs=4
    )
    m_lgb.fit(X_train, y_train)
    
    # Model 2: CatBoost
    print("  -> Training CatBoost...")
    m_cat = CatBoostClassifier(
        iterations=350,
        learning_rate=0.03,
        depth=6,
        auto_class_weights='Balanced',
        random_seed=42,
        verbose=False,
        thread_count=4
    )
    m_cat.fit(X_train, y_train)
    
    # Model 3: XGBoost
    print("  -> Training XGBoost...")
    m_xgb = xgb.XGBClassifier(
        n_estimators=350,
        learning_rate=0.03,
        max_depth=6,
        scale_pos_weight=scale_pos,
        random_state=42,
        eval_metric='logloss',
        n_jobs=4
    )
    m_xgb.fit(X_train, y_train)
    
    # Predictions
    p_lgb = m_lgb.predict_proba(X_test)[:, 1]
    p_cat = m_cat.predict_proba(X_test)[:, 1]
    p_xgb = m_xgb.predict_proba(X_test)[:, 1]
    
    # Soft Voting Consensus Probability
    probs = (p_lgb * 0.40) + (p_cat * 0.35) + (p_xgb * 0.25)
    
    joblib.dump({
        'lightgbm': m_lgb,
        'catboost': m_cat,
        'xgboost': m_xgb,
        'weights': [0.40, 0.35, 0.25],
        'features': avail_cols
    }, MODELS_DIR / 'onset_ensemble.joblib')
    
    roc = roc_auc_score(y_test, probs)
    pr = average_precision_score(y_test, probs)
    
    print(f"\n[Exp 5 Test Results] Ensemble ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")
    
    results = {
        'experiment': 'exp5_multimodel_stacking_monsoon',
        'description': '3-Way Stacking Ensemble (LightGBM 40% + CatBoost 35% + XGBoost 25%) on Monsoon dataset with 29 selected features',
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'test_floods': int(y_test.sum()),
        'test_dry': int((1 - y_test).sum()),
        'roc_auc': round(float(roc), 4),
        'pr_auc': round(float(pr), 4),
        'individual_models': {
            'lightgbm_roc': round(float(roc_auc_score(y_test, p_lgb)), 4),
            'catboost_roc': round(float(roc_auc_score(y_test, p_cat)), 4),
            'xgboost_roc': round(float(roc_auc_score(y_test, p_xgb)), 4),
        },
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
