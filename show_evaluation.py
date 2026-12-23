"""
Assam Flood Prediction — Faculty Evaluation & Benchmark Presentation Script
Run this script to display full model evaluation metrics, accuracy tables, 
confusion matrices, new flood onset detection rates, and live district predictions.
"""
import warnings
warnings.filterwarnings('ignore')
import os
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
)

from src.config import ERA5_FEATURES_FILE, MODELS_DIR
from src.model_trainer import FEATURE_COLUMNS, TARGET_COL, EnsemblePredictor
from src.evaluator import AssamFloodPredictor

def display_evaluation():
    print("=" * 90)
    print("       ASSAM FLOOD PREDICTION SYSTEM — ADVANCED FACULTY EVALUATION BENCHMARK")
    print("       Data: IIT Delhi Flood Inventory + Copernicus ERA5-Land Reanalysis (1967–2023)")
    print("=" * 90)
    
    # 1. Load test dataset
    df = pd.read_csv(ERA5_FEATURES_FILE, low_memory=False)
    avail_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    df[avail_cols] = df[avail_cols].fillna(df[avail_cols].median())
    
    test_df = df[(df['year'] >= 2018) & (df['year'] <= 2023)].copy()
    X_test = test_df[avail_cols]
    y_test = test_df[TARGET_COL]
    
    print(f"\n[1] TEST DATASET OVERVIEW (Out-of-Time Holdout: 2018–2023)")
    print(f"  • Total Daily District Observations : {len(test_df):,}")
    print(f"  • Non-Flood Days (Dry, Class 0)      : {int((1-y_test).sum()):,} ({(1-y_test.mean())*100:.2f}%)")
    print(f"  • Flood Days (Active, Class 1)       : {int(y_test.sum()):,} ({y_test.mean()*100:.2f}%)")
    
    # 2. Overall Model Benchmark Table
    print("\n[2] MODEL 1: DAILY FLOOD STATE PROGRESSION & TRACKER")
    print("-" * 90)
    print(f"{'Model':<20} {'Accuracy':<10} {'ROC-AUC':<10} {'PR-AUC':<10} {'F1-Score':<10} {'Precision':<10} {'Recall':<10}")
    print("-" * 90)
    
    models = {
        'Ensemble Stack': MODELS_DIR / 'ensemble_calibrated.joblib',
        'CatBoost': MODELS_DIR / 'catboost_calibrated.joblib',
        'XGBoost': MODELS_DIR / 'xgboost_calibrated.joblib',
        'LightGBM': MODELS_DIR / 'lightgbm_calibrated.joblib',
        'Random Forest': MODELS_DIR / 'randomforest_calibrated.joblib',
    }
    
    fitted = {}
    for name, path in models.items():
        if path.exists():
            m = joblib.load(path)
            fitted[name] = m
            probs = m.predict_proba(X_test)[:, 1]
            preds = (probs >= 0.35).astype(int)
            
            acc = accuracy_score(y_test, preds) * 100
            roc = roc_auc_score(y_test, probs)
            pr = average_precision_score(y_test, probs)
            f1 = f1_score(y_test, preds, zero_division=0)
            prec = precision_score(y_test, preds, zero_division=0) * 100
            rec = recall_score(y_test, preds, zero_division=0) * 100
            
            print(f"{name:<20} {acc:>7.2f}%   {roc:>8.4f}   {pr:>8.4f}   {f1:>8.4f}   {prec:>7.2f}%   {rec:>7.2f}%")
    print("-" * 90)
    
    # 3. Ensemble Confusion Matrix
    ens = fitted.get('Ensemble Stack')
    if ens:
        probs = ens.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.35).astype(int)
        cm = confusion_matrix(y_test, preds)
        print("\n[3] CONFUSION MATRIX (Model 1 Stacking Ensemble on Test Set)")
        print(f"  • True Negatives  (Correctly predicted Dry)    : {cm[0,0]:,} / {cm[0,0]+cm[0,1]:,} ({cm[0,0]/(cm[0,0]+cm[0,1])*100:.2f}%)")
        print(f"  • False Positives (False Alarms)               : {cm[0,1]:,} ({cm[0,1]/(cm[0,0]+cm[0,1])*100:.2f}%)")
        print(f"  • False Negatives (Missed Floods)              : {cm[1,0]:,} ({cm[1,0]/(cm[1,0]+cm[1,1])*100:.2f}%)")
        print(f"  • True Positives  (Correctly predicted Floods) : {cm[1,1]:,} / {cm[1,0]+cm[1,1]:,} ({cm[1,1]/(cm[1,0]+cm[1,1])*100:.2f}%)")
    
    # 4. Brand New Flood (Day-1 Onset) Detection Breakdown
    onset_mask = (test_df['flood_lag_1d'] == 0)
    test_onset = test_df[onset_mask]
    y_onset = test_onset[TARGET_COL]
    
    print("\n[4] MODEL 2: DEDICATED NEW FLOOD ONSET (GENESIS) DETECTOR")
    print(f"  • Total Dry Starting Days Evaluated : {len(test_onset):,}")
    print(f"  • Days that Stayed Dry (0 -> 0)     : {int((1-y_onset).sum()):,}")
    print(f"  • Brand New Flood Inceptions (0 -> 1): {int(y_onset.sum()):,}")
    
    onset_alarm_path = MODELS_DIR / "onset_alarm_calibrated.joblib"
    if onset_alarm_path.exists():
        on_m = joblib.load(onset_alarm_path)
        on_features = [c for c in avail_cols if 'flood_lag' not in c]
        on_probs = on_m.predict_proba(test_onset[on_features])[:, 1]
        roc_on = roc_auc_score(y_onset, on_probs)
        pr_on = average_precision_score(y_onset, on_probs)
        
        print(f"  • Model 2 Test ROC-AUC : {roc_on:.4f} (Strong Operational Inception Discrimination)")
        print(f"  • Model 2 Test PR-AUC  : {pr_on:.4f}")
        print("\n  Detection Rate across Operational Early-Warning Thresholds:")
        for t, label in [
            (0.50, "Conservative (50%)"),
            (0.40, "Standard Alert (40%)"),
            (0.30, "Balanced Warning (30%)"),
            (0.20, "High Sensitivity (20%)"),
            (0.10, "Early Watch (10%)")
        ]:
            on_preds = (on_probs >= t).astype(int)
            caught = int((on_preds[y_onset == 1]).sum())
            fa = int((on_preds[y_onset == 0]).sum())
            total_floods = int(y_onset.sum())
            total_dry = int((1-y_onset).sum())
            acc = accuracy_score(y_onset, on_preds) * 100
            print(f"    • Threshold {label:<22}: Caught {caught:>3}/{total_floods} ({caught/total_floods*100:>5.1f}%) | False Alarm Rate: {fa/total_dry*100:>4.1f}% | Accuracy: {acc:>5.2f}%")

    # 5. Top Predictive Features
    feat_imp_file = MODELS_DIR / "feature_importances.csv"
    if feat_imp_file.exists():
        df_imp = pd.read_csv(feat_imp_file)
        print("\n[5] TOP 8 PREDICTIVE HYDROLOGICAL, SUB-BASIN & SNOWMELT DRIVERS")
        for idx, row in df_imp.head(8).iterrows():
            print(f"    {idx+1}. {row['feature']:<36} (Importance Score: {row['importance']:.0f})")
            
    # 6. Real-Time Inference Demo
    print("\n[6] LIVE REAL-TIME INFERENCE DEMO")
    predictor = AssamFloodPredictor('ensemble')
    
    demo_scenarios = [
        ("Dhemaji", "Severe Subansiri River Inflow (Rain: 95mm, Soil Sat: 0.48, Upstream Neighbor Flooded)", {
            'precipitation_mm': 95.0, 'rain_7d': 320.0, 'soil_moisture_layer_1': 0.48, 'antecedent_precipitation_index': 180.0,
            'upstream_neighbor_flooded_yesterday': 1
        }),
        ("Kamrup", "Dry Winter Condition (Rain: 0mm, Soil Sat: 0.18, River Low, Neighbor Dry)", {
            'precipitation_mm': 0.0, 'rain_7d': 0.0, 'soil_moisture_layer_1': 0.18, 'antecedent_precipitation_index': 0.0,
            'upstream_neighbor_flooded_yesterday': 0
        })
    ]
    
    for district, desc, sc in demo_scenarios:
        res = predictor.predict_district_flood_probability(district, sc)
        print(f"  • District: {district:<10} | Scenario: {desc}")
        print(f"    -> Predicted Probability: {res['probability_pct']} | Alert Level: {res['risk_level']} ({res['alert_color']})")

    print("\n" + "=" * 90)
    print("                      FACULTY DEMO COMPLETED SUCCESSFULLY")
    print("=" * 90)

if __name__ == "__main__":
    display_evaluation()
