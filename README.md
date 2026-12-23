# Assam Flood Prediction System (1967–2023)

**Next-Day ($t+1$) District-Level Flood State Progression & New Flood Onset Forecasting across all 33 Districts of Assam using Copernicus ERA5-Land Reanalysis, IIT Delhi Flood Inventory v3, and India-WRIS CWC River Gauge Telemetry.**

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![ML Stack](https://img.shields.io/badge/Models-LightGBM%20%7C%20CatBoost%20%7C%20XGBoost-teal)
![Study Region](https://img.shields.io/badge/Region-33%20Assam%20Districts-orange)
![Time Span](https://img.shields.io/badge/Data-1967--2023%20(687k%20obs)-green)
![License](https://img.shields.io/badge/License-MIT-slate)

> ### Primary Research Paper & Case Study
> **["Machine Learning for Flood Forecasting in the Brahmaputra Basin, Assam, India: A District-Level Case Study"](Assam_Flood_ML_IEEE_Paper.docx)**  
> **Author:** Krishnanshu Agrawal — School of Electrical Engineering, Vellore Institute of Technology (VIT), Vellore, India  
> **Full IEEE Manuscript (`.docx`):** [`Assam_Flood_ML_IEEE_Paper.docx`](Assam_Flood_ML_IEEE_Paper.docx)  
> *This manuscript documents the complete study area formulation, 57-year multi-source data fusion, 72-feature physical hydrology taxonomy, dual-model architecture, six controlled onset-detection experiments, CWC gauge telemetry integration, operational system comparison (GloFAS / Google Flood Hub), and transboundary/embankment failure analysis.*

---

## Overview

Every monsoon, floods across the **Brahmaputra and Barak River Basins** affect over 40% of Assam's land area and tens of millions of residents. Forecasting these events at the administrative district level requires addressing two distinct operational challenges:

1. **Multi-Source Hydrological Physics & Transboundary Blind Spots:** Local rainfall alone does not drive Brahmaputra flooding—over half of the inflow originates from upstream Himalayan snowmelt and tributary catchments (Subansiri, Siang, Manas/Beki, Jia Bharali, Dibang/Lohit, and Barak).
2. **The Rare-Event Accuracy Paradox:** Predicting whether an ongoing flood continues tomorrow is dominated by flood persistence (`flood_lag_1d`). Predicting whether a **brand-new flood will start tomorrow from a dry day** ($0 \rightarrow 1$) is an extreme rare-event problem (**0.91% positive rate** in the 2018–2023 test set: 518 onsets out of 56,893 dry days). A naive all-zero classifier scores **99.09% accuracy** while catching **0 floods**.

To solve both problems cleanly without target leakage, this repository implements a **Dual-Architecture Forecasting System**:
- **Model 1 (State Progression Tracker):** Calibrated stacking ensemble (`LightGBM + CatBoost + XGBoost`) tracking daily flood state across all days (**98.07% accuracy**, **0.9924 ROC-AUC**, **96.65% recall**).
- **Model 2 (New Flood Onset Detector):** Dedicated genesis classifier trained strictly on dry starting days (`flood_lag_1d == 0`) with autoregressive flood lags removed, evaluated across 6 controlled experiments (`base` + `exp1`–`exp6`) including physical feature pruning, hard negative mining, 3-way ensembling, and in-situ **Central Water Commission (CWC)** river water level telemetry.

---

## Study Area, River Network & Historical Climatology

The spatial pipeline maps all **33 official Assam districts** to nearest $0.1^\circ$ ERA5-Land grid points, assigns SRTM-aligned topographic geomorphology (`elevation_m`, `slope_deg`, `dist_to_brahmaputra_km`, `twi_index`), and routes upstream-to-downstream river adjacency edges and CWC station `ESTL303` (Jia Bharali, Sonitpur).

![Assam 33-District Spatial Network](reports/figures/figure1_assam_basin_spatial_network.png)

Exploratory analysis across **687,027 daily district observations (1967–2023)** reveals both the geographic concentration of flood burden (led by Upper Assam floodplain districts such as Dhemaji and Lakhimpur) and multi-decadal reporting drift prior to standardized ASDMA/satellite logging in 2000.

<p align="center">
  <img src="reports/figures/figure2_district_flood_climatology_eda.png" alt="District Flood Climatology and Seasonality" width="100%" />
</p>

![Historical Timeline and Train/Test Split](reports/figures/figure3_timeline_train_test_split.png)

- **1967–1999:** Pre-ASDMA sparse telegraphic reporting era (retained for historical continuity, excluded from modern model training to avoid zero-inflation bias).
- **2000–2017:** Modern training partition (**201,658** observations).
- **2018–2023:** Strict out-of-time future holdout test set (**72,303** observations; **15,410** flood-days, **56,893** dry-days, **518** new flood onsets).

---

## Dual-Model Architecture & Feature Engineering

### 72-Variable Hydrodynamic Feature Store
Features span seven physical subsystems (`src/feature_engineering.py`) strictly computed from information available on or before day $t$ to predict flood risk on day $t+1$:

![72 Hydrodynamic Features Taxonomy](reports/figures/figure4_feature_tree_hierarchy.png)

### Dual-Architecture Inference & Tiered Civil Alert Pipeline
Using a standard 50% threshold misses more than half of new flood inceptions. The system therefore calibrates operational alert tiers around a **$\theta = 0.35$** warning cutoff:

| Probability Tier | Alert Level | Operational Action |
| :--- | :--- | :--- |
| $P < 10\%$ | **Green (Clear)** | Normal monitoring and routine gauge telemetry |
| $10\% \le P < 35\%$ | **Yellow (Watch)** | Advisory watch; pre-position SDRF/NDRF boats & relief kits |
| $35\% \le P < 50\%$ | **Orange (Warning)** | Recommended operating cutoff ($\theta = 0.35$); clear drains & alert village councils |
| $P \ge 50\%$ | **Red (Emergency)** | High-confidence riverbank and embankment evacuation |

![Dual Architecture Pipeline](reports/figures/figure5_dual_architecture_compact.png)

---

## Benchmark Results (Strict Out-of-Time Holdout: 2018–2023)

### Model 1: Daily Flood State Progression Tracker (All 72,303 Test Observations, $\theta = 0.35$)

| Model | Accuracy | ROC-AUC | PR-AUC | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ensemble Stack** | **98.07%** | **0.9924** | **0.9807** | **0.9552** | 94.43% | 96.65% |
| **CatBoost** | 98.05% | 0.9920 | 0.9784 | 0.9550 | 94.11% | 96.92% |
| **XGBoost** | **98.27%** | 0.9923 | 0.9782 | **0.9592** | **96.56%** | 95.29% |
| **LightGBM** | 97.45% | 0.9916 | 0.9744 | 0.9419 | 91.52% | 97.02% |
| **Random Forest** | 96.56% | 0.9866 | 0.9607 | 92.35% | 87.82% | **97.37%** |

![Model 1 Benchmark and Model 2 ROC Suite](reports/figures/figure13_model1_benchmark_and_roc_suite.png)

---

### Model 2: New Flood Onset Detector Experiments (`base` + `exp1`–`exp6`)

Each experiment isolates one modeling hypothesis on dry starting days (`flood_lag_1d == 0`):

| Experiment | Configuration | Test Window | Features | ROC-AUC | Acc @ 0.35 | FAR @ 0.35 | Recall @ 0.35 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base`** | Baseline LightGBM (Default Class Weight) | Full Year (56,893) | 50+ | **0.8183** | 83.71% | 16.05% | 56.8% (294/518) |
| **`exp1`** | Monsoon-Only Isolation | Apr–Oct (31,565) | 50+ | 0.7412 | 77.92% | 21.76% | 53.2% (217/408) |
| **`exp2`** | Pruned 29 Physical Hydrological Drivers | Full Year (56,893) | 29 | 0.7467 | 73.74% | 26.16% | **62.4%** (323/518) |
| **`exp3`** | Pruned 29 Features + Monsoon Window | Apr–Oct (31,565) | 29 | 0.7136 | 67.00% | 32.91% | 60.3% (246/408) |
| **`exp4`** | Cost-Sensitive Hard Negative Mining | Apr–Oct (31,565) | 29 | 0.7121 | **94.36%** | **4.62%** | 16.2% (66/408) |
| **`exp5`** | **3-Way Stacking (LGBM + CatBoost + XGB)** | Apr–Oct (31,565) | 29 | 0.7215 | 64.21% | 35.82% | **66.2%** (270/408) |
| **`exp6`** | Sonitpur CWC Ground Gauge Telemetry Fusion | Apr–Oct (681) | 16 | 0.6516 | **83.26%** | **15.59%** | 28.6% (4/14) |

> At the high-sensitivity $\theta = 0.30$ advisory threshold, **Exp 5** reaches **74.0% onset recall (302/408)**, while extending **Exp 6** CWC gauge gating across the 8-district downstream corridor eliminates **342 false alarm days** at $\theta = 0.35$ (**69.1% recall**) and **289 false alarm days** at $\theta = 0.30$ (**75.1% recall**, 299/398).

<p align="center">
  <img src="reports/figures/figure6_roc_pr_curve_model2.png" alt="Model 2 ROC and PR Curve" width="49%" />
  <img src="reports/figures/figure7_threshold_tradeoff_tiers.png" alt="Threshold Tradeoff Tiers" width="49%" />
</p>

<p align="center">
  <img src="reports/figures/figure8_feature_importance_shift.png" alt="Feature Importance Shift" width="49%" />
  <img src="reports/figures/figure9_benchmark_recall_far_comparison.png" alt="Benchmark Recall vs FAR" width="49%" />
</p>

![Confusion Matrices Baseline vs Exp 5](reports/figures/figure10_confusion_matrices_baseline_exp5.png)

---

### In-Situ CWC River Telemetry Impact (India-WRIS Station `ESTL303`)

Integrating real ultrasonic water-level telemetry from **CWC Station `ESTL303` (Jia Bharali River, Sonitpur; Danger Level = 77.0 m)** verifies physical channel state before issuing downstream alerts:

<p align="center">
  <img src="reports/figures/figure11_cwc_hydrograph_danger_level.png" alt="CWC Station ESTL303 Hydrograph" width="49%" />
  <img src="reports/figures/figure12_gauge_gating_false_alarm_reduction.png" alt="Statewide Gauge Gating False Alarm Reduction" width="49%" />
</p>

---

## Research Paper & Technical Reports

| Document | Format | Description |
| :--- | :---: | :--- |
| **[`Assam_Flood_ML_IEEE_Paper.docx`](Assam_Flood_ML_IEEE_Paper.docx)** | **IEEE Word (`.docx`)** | **Primary research paper & district-level case study manuscript** covering study area, data fusion, 72-feature taxonomy, dual models, 6 experiments, CWC telemetry, and limitations. |
| [`reports/ASSAM_FLOOD_ML_CASE_STUDY.md`](reports/ASSAM_FLOOD_ML_CASE_STUDY.md) | Markdown | Detailed technical case study companion with experimental breakdowns and operational benchmark comparison. |
| [`reports/DATA_PREPARATION_TECHNICAL_MANUAL.md`](reports/DATA_PREPARATION_TECHNICAL_MANUAL.md) | Markdown | Data engineering manual covering district name harmonization, Haversine grid matching, and unit conversions. |
| [`reports/data_audit_report.md`](reports/data_audit_report.md) | Markdown | Automated data completeness and physical bounds audit report. |
| [`reports/model_evaluation_report.md`](reports/model_evaluation_report.md) | Markdown | Automated Model 1 evaluation report. |
| [`experiments/EXPERIMENT_RESULTS_REPORT.md`](experiments/EXPERIMENT_RESULTS_REPORT.md) | Markdown | Master benchmark comparison across `base` and `exp1`–`exp6`. |

---

## Repository Structure

```text
├── Assam_Flood_ML_IEEE_Paper.docx       # Primary IEEE case study manuscript
├── README.md                            # Project overview, visual results & reproduction guide
├── main.py                              # End-to-end CLI pipeline (inventory -> weather -> features -> audit -> train -> infer)
├── show_evaluation.py                   # Interactive benchmark, confusion matrix & live inference demo
├── requirements.txt                     # Python dependencies
├── api_info.example.txt                 # Template for Copernicus CDS API credentials (copy to api_info.txt)
├── India_Flood_Inventory_v3.csv         # IIT Delhi India Flood Inventory v3 input dataset
├── LICENSE                              # MIT License
├── src/
│   ├── config.py                        # 33 district profiles, river adjacency graph, aliases & ERA5 variables
│   ├── inventory_cleaner.py             # District normalization & multi-day interval expansion
│   ├── cds_downloader.py                # Resumable Copernicus CDS ERA5-Land NetCDF downloader
│   ├── weather_processor.py             # NetCDF daily aggregation, unit conversion & climatology fallback
│   ├── feature_engineering.py           # 72 hydrological, catchment, snowmelt & soil saturation features
│   ├── data_auditor.py                  # Automated data quality & physical bounds auditing
│   ├── model_trainer.py                 # Dual-model training & isotonic probability calibration
│   └── evaluator.py                     # Real-time district inference utility (AssamFloodPredictor)
├── experiments/
│   ├── compare_all_experiments.py       # Master leaderboard & Markdown summary generator
│   ├── EXPERIMENT_RESULTS_REPORT.md     # Auto-generated comparative table
│   ├── base/                            # Baseline Model 2 (Full Year, 50+ features)
│   ├── exp1_monsoon_only/               # Exp 1: Apr–Oct monsoon isolation
│   ├── exp2_selected_features_full_year/# Exp 2: 29 physical hydrological features
│   ├── exp3_selected_features_monsoon/  # Exp 3: 29 features + Apr–Oct
│   ├── exp4_cost_sensitive_fpr_penalty/ # Exp 4: Hard negative mining
│   ├── exp5_multimodel_stacking_monsoon/# Exp 5: 3-way ensemble (LGBM + CatBoost + XGBoost)
│   └── exp6_ground_gauge_telemetry/     # Exp 6: India-WRIS CWC water-level fusion
├── scripts/
│   ├── generate_figures_1_2_13.py       # Spatial map, climatology EDA & Model 1/2 ROC suite
│   ├── generate_figure3.py              # Historical flood trajectory & train/test split
│   ├── generate_figure4_tree.py         # 72-feature taxonomy diagram
│   ├── generate_figure5.py              # Full dual-architecture block diagram
│   ├── generate_figure5_compact.py      # Compact dual-architecture & alert tier pipeline
│   ├── generate_figure6_figure7.py      # Model 2 ROC/PR & threshold trade-off curves
│   ├── generate_figures_8_9_10_11.py    # Feature shift, Exp 1–6 bar chart, confusion matrices & ESTL303 hydrograph
│   └── generate_false_alarm_reduction_table.py # Statewide CWC gauge gating summary graphic
├── models/                              # Pre-trained calibrated models for immediate inference
├── data/
│   ├── raw/                             # Raw India-WRIS CWC Sonitpur telemetry (ERA5 NetCDFs gitignored)
│   └── processed/                       # District coordinates, CWC daily stage & cleaned Assam inventory
└── reports/
    ├── figures/                         # All 14 publication-ready 300 DPI visualizations
    ├── ASSAM_FLOOD_ML_CASE_STUDY.md
    ├── DATA_PREPARATION_TECHNICAL_MANUAL.md
    ├── data_audit_report.md
    └── model_evaluation_report.md
```

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
git clone https://github.com/Krishnanshu06/Assam-Flood-prediction.git
cd Assam-Flood-prediction
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Immediate Inference (Using Pre-Trained Models)
Pre-trained calibrated models are included in `models/`, so you can run a live district forecast test right away:
```bash
python main.py --step infer
```

### 3. Rebuild Datasets Locally (Required for Full Training & Evaluation Scripts)
Large intermediate weather/feature CSVs (`era5_land_daily.csv` ~94 MB and `era5_land_flood_features.csv` ~385 MB) are excluded from Git via `.gitignore` to respect GitHub file size limits. Regenerate them locally from the included flood inventory:

```bash
# Optional: configure Copernicus CDS API credentials if downloading raw ERA5-Land NetCDFs
cp api_info.example.txt api_info.txt
# Edit api_info.txt with your CDS key, or run directly using the built-in climatological synthesis fallback:

python main.py --step all
```

### 4. Run Full Evaluation, Experiments & Figure Generation
```bash
# Faculty evaluation benchmark & threshold analysis
python show_evaluation.py

# Run individual onset experiments and regenerate the master comparison table
python experiments/exp5_multimodel_stacking_monsoon/run_exp5.py
python experiments/exp6_ground_gauge_telemetry/run_exp6.py
python experiments/compare_all_experiments.py

# Regenerate visualizations into reports/figures/
python scripts/generate_figures_1_2_13.py
python scripts/generate_figure3.py
python scripts/generate_figure4_tree.py
python scripts/generate_figure5_compact.py
python scripts/generate_figure6_figure7.py
python scripts/generate_figures_8_9_10_11.py
python scripts/generate_false_alarm_reduction_table.py
```

---

## License
Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
