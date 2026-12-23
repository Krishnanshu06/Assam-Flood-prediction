# Assam Flood Prediction — Model 2 (Onset Detector) Experimental Results

**Objective:** Systematically improve new flood inception detection ($t+1$) while reducing false alarms on non-flood days.

---

## 1. Experimental Summary Table (Evaluated at Operating Threshold = 0.35)

| Experiment | Configuration | Test Dataset | Features | ROC-AUC | Overall Accuracy | False Alarm Rate (FAR) | False Alarms (FP) | Floods Caught (Recall) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **base** | Baseline (Full Year, 50+ features, Default Weighting) | `Full Year` | `50+ feats` | **0.8183** | **83.71%** | **16.05%** | 9,046 / 56,375 | **56.8%** (294/518) |
| **exp1_monsoon_only** | Exp 1: Monsoon-Only (Apr–Oct, 50+ features) | `Apr–Oct` | `50+ feats` | **0.7412** | **77.92%** | **21.76%** | 6,780 / 31,157 | **53.2%** (217/408) |
| **exp2_selected_features_full_year** | Exp 2: Selected 29 Features (Full Year) | `Full Year` | `29 feats` | **0.7467** | **73.74%** | **26.16%** | 14,745 / 56,375 | **62.4%** (323/518) |
| **exp3_selected_features_monsoon** | Exp 3: Selected 29 Features (Monsoon Apr–Oct) | `Apr–Oct` | `29 feats` | **0.7136** | **67.00%** | **32.91%** | 10,253 / 31,157 | **60.3%** (246/408) |
| **exp4_cost_sensitive_fpr_penalty** | Exp 4: Cost-Sensitive Hard Negative Mining (False Alarm Cut) | `Apr–Oct` | `29 feats` | **0.7121** | **94.36%** | **4.62%** | 1,438 / 31,157 | **16.2%** (66/408) |
| **exp5_multimodel_stacking_monsoon** | Exp 5: 3-Way Ensemble (LGBM + CatBoost + XGBoost on Monsoon) | `Apr–Oct` | `29 feats` | **0.7215** | **64.21%** | **35.82%** | 11,159 / 31,157 | **66.2%** (270/408) |
| **exp6_ground_gauge_telemetry** | Exp 6: Real CWC Ground Gauge Telemetry Fusion (India-WRIS) | `Apr–Oct` | `50+ feats` | **0.6516** | **83.26%** | **15.59%** | 104 / 667 | **28.6%** (3/14) |

---

## 2. Threshold Comparison Matrix (0.50 vs 0.35 vs 0.20)

| Experiment | Metric | Th = 0.50 (Conservative) | Th = 0.35 (Recommended) | Th = 0.20 (High Recall) |
| :--- | :--- | :---: | :---: | :---: |
| **base** | Recall (Floods Caught)<br>False Alarm Rate (FAR)<br>Accuracy | 43.8% (227 floods)<br>11.52% (6494 alarms)<br>88.07% | 56.8% (294 floods)<br>16.05% (9046 alarms)<br>83.71% | 69.1% (358 floods)<br>22.40% (12629 alarms)<br>77.52% |
| **exp1_monsoon_only** | Recall (Floods Caught)<br>False Alarm Rate (FAR)<br>Accuracy | 36.0% (147 floods)<br>14.00% (4362 alarms)<br>85.35% | 53.2% (217 floods)<br>21.76% (6780 alarms)<br>77.92% | 65.9% (269 floods)<br>33.27% (10366 alarms)<br>66.72% |
| **exp2_selected_features_full_year** | Recall (Floods Caught)<br>False Alarm Rate (FAR)<br>Accuracy | 48.6% (252 floods)<br>18.40% (10374 alarms)<br>81.30% | 62.4% (323 floods)<br>26.16% (14745 alarms)<br>73.74% | 73.5% (381 floods)<br>34.73% (19581 alarms)<br>65.34% |
| **exp3_selected_features_monsoon** | Recall (Floods Caught)<br>False Alarm Rate (FAR)<br>Accuracy | 44.9% (183 floods)<br>20.52% (6393 alarms)<br>79.03% | 60.3% (246 floods)<br>32.91% (10253 alarms)<br>67.00% | 79.4% (324 floods)<br>49.77% (15508 alarms)<br>50.60% |
| **exp4_cost_sensitive_fpr_penalty** | Recall (Floods Caught)<br>False Alarm Rate (FAR)<br>Accuracy | 10.8% (44 floods)<br>2.30% (716 alarms)<br>96.58% | 16.2% (66 floods)<br>4.62% (1438 alarms)<br>94.36% | 24.8% (101 floods)<br>9.79% (3049 alarms)<br>89.37% |
| **exp5_multimodel_stacking_monsoon** | Recall (Floods Caught)<br>False Alarm Rate (FAR)<br>Accuracy | 47.3% (193 floods)<br>21.70% (6760 alarms)<br>77.90% | 66.2% (270 floods)<br>35.82% (11159 alarms)<br>64.21% | 84.8% (346 floods)<br>56.25% (17526 alarms)<br>44.28% |
| **exp6_ground_gauge_telemetry** | Recall (Floods Caught)<br>False Alarm Rate (FAR)<br>Accuracy | — (Evaluated at θ = 0.35) | 28.6% (3 floods)<br>15.59% (104 alarms)<br>83.26% | — (Evaluated at θ = 0.35) |
