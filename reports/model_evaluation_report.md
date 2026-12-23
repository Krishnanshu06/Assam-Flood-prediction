# Enhanced Assam Flood Prediction — Performance & Accuracy Report

**Evaluation Date:** 2026-10-08 17:31:14 UTC  
**Target:** Next-Day Flood Risk Prediction ($P(\text{Flood}_{t+1} = 1 \mid \mathbf{x}_{1:t})$)  
**Evaluation Set:** Strict Out-of-Time Test Set (2018–2023, 72,303 daily district observations)  

---

## 1. Model Accuracy & Benchmark Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Loss | Optimal Threshold |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | **97.96%** | 96.93% | 93.37% | **0.9512** | **0.9916** | **0.9744** | 0.0175 | 0.39 |
| **CatBoost** | **98.46%** | 96.88% | 95.87% | **0.9637** | **0.9920** | **0.9784** | 0.0153 | 0.43 |
| **XGBoost** | **98.27%** | 96.56% | 95.29% | **0.9592** | **0.9923** | **0.9782** | 0.0166 | 0.34 |
| **RandomForest** | **96.58%** | 87.87% | 97.37% | **0.9238** | **0.9866** | **0.9607** | 0.0255 | 0.37 |
| **Ensemble_Stack** | **98.40%** | 96.49% | 96.00% | **0.9624** | **0.9924** | **0.9807** | 0.0161 | 0.39 |

---

## 2. Confusion Matrix (Ensemble Model on 2018–2023 Test Set)

| Metric | Count | Description |
|---|---:|---|
| **True Negatives** | **56,355** | Correctly predicted non-flood days |
| **False Positives** | **538** | False alarms |
| **False Negatives** | **617** | Missed flood days |
| **True Positives** | **14,793** | Correctly predicted flood events |

---

## 3. Top Predictive Hydrological, Catchment & Terrain Drivers

| Rank | Feature | Category | Importance Score |
|---|---|---|---|
| 1 | `sin_doy` | Enhanced Driver | 3354 |
| 2 | `cos_doy` | Enhanced Driver | 1724 |
| 3 | `rain_max_14d` | Enhanced Driver | 674 |
| 4 | `tributary_inflow_cum7` | Enhanced Driver | 644 |
| 5 | `tributary_inflow_cum14` | Enhanced Driver | 614 |
| 6 | `rain_30d` | Enhanced Driver | 606 |
| 7 | `dist_to_brahmaputra_km` | Enhanced Driver | 585 |
| 8 | `soil_moisture_layer_3` | Enhanced Driver | 530 |
| 9 | `flood_lag_1d` | Enhanced Driver | 499 |
| 10 | `wind_speed` | Enhanced Driver | 481 |
| 11 | `soil_moisture_layer_2` | Enhanced Driver | 475 |
| 12 | `upstream_neighbor_flooded_yesterday` | Enhanced Driver | 448 |
| 13 | `twi_index` | Enhanced Driver | 445 |
| 14 | `pressure_hpa` | Enhanced Driver | 445 |
| 15 | `latitude` | Enhanced Driver | 442 |

---

## 4. Key Accuracy Breakthroughs

1. **Tributary Sub-Basin Routing:** Mapping specific feeder rivers (Subansiri, Manas/Beki, Jia Bharali, Barak) directly to receiving districts eliminated cross-basin false alarms.
2. **Spatial Adjacency Networks:** Inundation status of immediate upstream river neighbors enabled precise tracking of moving flood crests.
3. **Himalayan Snowmelt & River Stage Proxies:** Physical runoff routing and snowmelt tracking pre-conditioned river channels before storm events.
