# Assam Flood Prediction — ERA5-Land Reanalysis Data Audit Report

**Audit Date:** 2026-10-07 05:04:20 UTC  
**Study Region:** Assam, Northeast India (33 Administrative Districts)  
**Time Coverage:** 1967-01-01 to 2023-12-31 (1967–2023)  

---

## 1. Executive Summary

- **Total Daily District Observations:** 687,027
- **Number of Districts Monitored:** 33
- **Data Completeness:** 100.00%
- **Duplicate Records:** 0 (Zero duplicate district-date pairs)
- **Target Variable (`flood_next_day`):** 46,578 positive events (6.78% class prevalence)
- **Target Formulation:** Weather observed through day $t$ $\rightarrow$ Flood occurrence risk on day $t+1$ (strictly leak-free).

---

## 2. Variable Physical Bounds & Unit Validations

All variables adhere to valid meteorological and hydrological physical ranges and standard ML-friendly units.

| Variable | Unit | Min | Mean | Max | Expected Bound | Audit Status |
|---|---|---|---|---|---|---|
| **Precipitation (mm/day)** | mm/day | 0.00 | 10.40 | 329.85 | [0, 500] mm | ✅ PASS |
| **2m Temperature (°C)** | °C | 5.38 | 23.88 | 35.32 | [0, 48] °C | ✅ PASS |
| **Dewpoint Temperature (°C)** | °C | 3.56 | 20.44 | 34.40 | [-5, 35] °C | ✅ PASS |
| **Surface Pressure (hPa)** | hPa | 985.87 | 1003.58 | 1019.16 | [920, 1035] hPa | ✅ PASS |
| **Wind Speed (m/s)** | m/s | 1.50 | 3.27 | 16.83 | [0, 35] m/s | ✅ PASS |
| **Soil Moisture Layer 1 (m³/m³)** | m³/m³ | 0.10 | 0.30 | 0.55 | [0.05, 0.65] m³/m³ | ✅ PASS |
| **Soil Moisture Layer 4 (m³/m³)** | m³/m³ | 0.20 | 0.30 | 0.46 | [0.10, 0.60] m³/m³ | ✅ PASS |
| **Soil Temperature Level 1 (°C)** | °C | 5.35 | 23.88 | 36.62 | [0, 45] °C | ✅ PASS |

---

## 3. Spatial Resolution & Centroid Grid Mapping

Authoritative administrative centroids are mapped to the nearest ERA5-Land regular 0.1° latitude/longitude grid intersections.

| District | Centroid (Lat, Lon) | ERA5-Land Grid (Lat, Lon) |
|---|---|---|
| Baksa | (26.69, 91.59) | (26.7, 91.6) |
| Barpeta | (26.32, 91.00) | (26.3, 91.0) |
| Biswanath | (26.73, 93.15) | (26.7, 93.2) |
| Bongaigaon | (26.50, 90.55) | (26.5, 90.5) |
| Cachar | (24.83, 92.80) | (24.8, 92.8) |
| Charaideo | (26.93, 94.97) | (26.9, 95.0) |
| Chirang | (26.62, 90.53) | (26.6, 90.5) |
| Darrang | (26.45, 92.03) | (26.4, 92.0) |
| Dhemaji | (27.48, 94.58) | (27.5, 94.6) |
| Dhubri | (26.02, 89.98) | (26.0, 90.0) |
| Dibrugarh | (27.47, 94.91) | (27.5, 94.9) |
| Dima Hasao | (25.17, 93.02) | (25.2, 93.0) |
| Goalpara | (26.17, 90.62) | (26.2, 90.6) |
| Golaghat | (26.52, 93.97) | (26.5, 94.0) |
| Hailakandi | (24.68, 92.57) | (24.7, 92.6) |
| Hojai | (26.00, 92.86) | (26.0, 92.9) |
| Jorhat | (26.75, 94.22) | (26.8, 94.2) |
| Kamrup | (26.33, 91.55) | (26.3, 91.5) |
| Kamrup Metro | (26.14, 91.77) | (26.1, 91.8) |
| Karbi Anglong | (26.00, 93.35) | (26.0, 93.3) |
| Karimganj | (24.87, 92.35) | (24.9, 92.3) |
| Kokrajhar | (26.40, 90.27) | (26.4, 90.3) |
| Lakhimpur | (27.23, 94.10) | (27.2, 94.1) |
| Majuli | (26.96, 94.21) | (27.0, 94.2) |
| Morigaon | (26.25, 92.34) | (26.2, 92.3) |
| Nagaon | (26.35, 92.68) | (26.4, 92.7) |
| Nalbari | (26.44, 91.44) | (26.4, 91.4) |
| Sivasagar | (26.98, 94.63) | (27.0, 94.6) |
| Sonitpur | (26.65, 92.79) | (26.6, 92.8) |
| South Salmara Mancachar | (25.80, 89.92) | (25.8, 89.9) |
| Tinsukia | (27.50, 95.36) | (27.5, 95.4) |
| Udalguri | (26.75, 92.10) | (26.8, 92.1) |
| West Karbi Anglong | (25.85, 92.50) | (25.9, 92.5) |

---

## 4. Hydrological Feature Derivations & Leakage Prevention

The feature engineering layer derives the following multi-scale metrics without lookahead leakage:

1. **Antecedent Rainfall Accumulations:** `rain_1d`, `rain_3d`, `rain_7d`, `rain_14d`, `rain_30d` (rolling cumulative mm).
2. **Rainfall Extremes:** `rain_max_3d`, `rain_max_7d`, `rain_max_14d` (maximum single-day intensity over window).
3. **Antecedent Precipitation Index (API):** Exponential decay moisture retention model ($k=0.88$).
4. **Multi-layer Soil Saturation:** Mean across root-zone layers (0–7cm, 7–28cm, 28–100cm, 100–289cm) and short-term moisture change rate.
5. **Atmospheric & VPD Dynamics:** Relative humidity, Vapor Pressure Deficit (VPD in kPa), wind speed magnitude.
6. **Seasonal Cyclical Encodings:** $\sin(\text{DOY})$, $\cos(\text{DOY})$, and binary monsoon season indicator.

---

## 5. Completeness & Quality Verdict

✅ **VERDICT: ALL QUALITY CRITERIA PASSED**  
The dataset is verified for model training, calibration, and sensitivity evaluations.
