# Data Engineering & Preparation Technical Manual: Assam Flood Prediction System

**Document Purpose:** Complete technical chronicle detailing the acquisition, cleaning, spatial harmonization, feature engineering, and validation of the multi-source dataset powering the Assam Flood Early Warning ML System.

---

## 1. High-Level Pipeline Architecture

```
┌────────────────────────────────┐       ┌─────────────────────────────────┐       ┌──────────────────────────────────┐
│  IIT Delhi Flood Inventory v3  │       │  Copernicus ECMWF ERA5-Land     │       │  India-WRIS / CWC Telemetry      │
│  • 1967–2023 (57 Years)        │       │  • 0.1° Gridded Hourly          │       │  • Jia Bharali River (ESTL303)   │
│  • Historical disaster events  │       │  • 14 atmospheric & hydro vars  │       │  • Ground-truth water stage (m)  │
└───────────────┬────────────────┘       └────────────────┬────────────────┘       └────────────────┬─────────────────┘
                │                                         │                                         │
                ▼                                         ▼                                         ▼
   [Disaster Target Cleaning]                [Spatial Geodesic Matching]               [Ground Telemetry Calibration]
   • Normalize district names                • Assign nearest 0.1° grid point          • Filter instrument spikes
   • Re-map split / merged borders           • Convert units to mm & mm/day            • Compute dH/dt rate-of-rise
   • Format chronological dates              • Aggregate 24h diurnal cycles            • Detect Danger Level breaches
                │                                         │                                         │
                └─────────────────────────┬───────────────┴─────────────────────────────────────────┘
                                          │
                                          ▼
                         [Temporal & Spatial Feature Fusion]
                         • 687,027 daily district observations
                         • 72 engineered hydrological, physical & geomorphic drivers
                         • Zero-leakage temporal target construction (t+1, t+2, t+3)
                                          │
                                          ▼
                         `data/processed/era5_land_flood_features.csv`
```

---

## 2. Raw Data Ingestion & Source Breakdown

We fused three disparate data sources representing different dimensions of flood physics:

| Dataset | Source Agency | Raw Format | Spatio-Temporal Domain | Core Information Extracted |
| :--- | :--- | :--- | :--- | :--- |
| **National Flood Inventory (v3)** | Dept. of Civil Engineering, IIT Delhi | CSV (`India_Flood_Inventory_v3.csv`, ~1.8 MB) | All-India daily records, filtered to **Assam (1967–2023)** | Ground-truth flood occurrence dates, event durations, district impact flags. |
| **ERA5-Land Gridded Reanalysis** | European Centre for Medium-Range Weather Forecasts (ECMWF) via CDS API | NetCDF-4 (`.nc`) and high-resolution NetCDF subsets | Hourly global reanalysis at **$0.1^\circ \times 0.1^\circ$ (~9 km resolution)** | 14 variables: multi-scale precipitation, 4-layer soil moisture, snowmelt, surface runoff, sub-surface runoff, temperature, dewpoint, pressure, $u/v$ wind. |
| **River Gauge Telemetry** | Central Water Commission (CWC) / India-WRIS (Ministry of Jal Shakti) | REST API JSON responses (`7,916 raw readings`) | Active telemetry stations along the Brahmaputra corridor (e.g., Station `ESTL303`) | Real-time ultrasonic water level ($m$), danger level threshold ($77.0\text{ m}$), daily stage delta ($dH/dt$). |

---

## 3. Data Auditing & Forensic Cleaning (Problems Found & Solved)

When merging raw historical inventories with gridded atmospheric models, severe data anomalies emerge. Below are the critical issues diagnosed and systematically fixed.

### Issue 1: Fifty-Seven Years of Administrative Border Mutations
* **The Problem:** Between 1967 and 2023, the administrative map of Assam expanded from 10 colonial-era districts to **33 official districts**. Historical records frequently listed districts under old names, misspelled variants, or sub-divisional taluks.
* **Examples in Raw Inventory:**
  * `marigaon` $\rightarrow$ Morigaon
  * `silchar` $\rightarrow$ Cachar
  * `north cachar hills` $\rightarrow$ Dima Hasao
  * `sibsagar` / `shib sagar` $\rightarrow$ Sivasagar
  * `kamrup rural` $\rightarrow$ Kamrup
  * `kamrup metropolitan` / `kamrup metro` $\rightarrow$ Kamrup Metro
  * `south salmara mancachar- mankachar` $\rightarrow$ South Salmara Mancachar
* **The Fix:** Implemented a canonical mapping dictionary in `src/config.py`:
  ```python
  DISTRICT_NAME_ALIASES = {
      'marigaon': 'Morigaon',
      'silchar': 'Cachar',
      'mancachar': 'South Salmara Mancachar',
      'north cachar hills': 'Dima Hasao',
      'kamrup rural': 'Kamrup',
      'kamrup metropolitan': 'Kamrup Metro',
      'sibsagar': 'Sivasagar',
      # ... normalized across all historical variants
  }
  ```
  Every record was coerced into the 33 official Census-recognized Assam districts.

---

### Issue 2: Spatial Resolution Mismatch (Point Centroids vs. 0.1° Grid)
* **The Problem:** ERA5-Land data is distributed on a regular geographic grid ($0.1^\circ \times 0.1^\circ$), whereas district administrations operate over geographic polygons spanning thousands of square kilometers.
* **The Fix:**
  1. Mapped authoritative latitude and longitude centroids for all 33 district administrative headquarters.
  2. Applied **Haversine Geodesic Distance Minimization** to pair each district centroid to its closest valid ERA5-Land land grid cell.
  3. Validated grid cell elevations against SRTM 30m Digital Elevation Models to ensure points were not assigned to high mountain peaks outside valley floodplains.
  4. Stored canonical pairings in `data/processed/district_coordinates.csv`.

---

### Issue 3: Multi-Decadal Historical Reporting Drift
* **The Problem:** During exploratory data analysis (EDA), we observed an apparent "explosion" of floods post-2000. In reality, floods were occurring in the 1970s and 1980s, but rural reporting in Assam was sparse and transmitted via paper dispatches. Post-2000, satellite remote sensing and the establishment of the Assam State Disaster Management Authority (ASDMA) standardized daily disaster logging.
* **The Fix:** Structured strict temporal evaluation windows:
  * **1967–1999:** Exploratory historical baseline (retained for long-term climate trend calculations).
  * **2000–2017:** High-quality modern training era (**201,658 daily district observations**).
  * **2018–2023:** Out-of-time strict holdout test era (**72,303 daily district observations**).

---

### Issue 4: Volumetric Unit Standardization
* **The Problem:** Raw ECMWF reanalysis outputs cumulative precipitation in meters ($m$), runoff as depth of water equivalent in meters, and volumetric soil water content as a decimal fraction ($m^3/m^3$).
* **The Fix:** Converted all hydrological components to millimeter equivalents ($mm$) and scaled soil moisture layers relative to typical alluvial soil porosity ($0.45\text{ m}^3/\text{m}^3$ saturation limit).

---

## 4. Topographic & Geomorphic Feature Engineering

Flood susceptibility is heavily governed by stationary landscape geometry. We paired each district centroid with GIS-derived geomorphic indices:

```csv
District,Elevation_m,Slope_deg,Dist_to_Brahmaputra_km,TWI_Index,Is_Floodplain
Baksa,88.0,1.2,45.0,12.8,1
Barpeta,43.0,0.4,12.0,15.2,1
Dhemaji,104.0,0.6,6.0,15.8,1
Dhubri,34.0,0.3,4.0,16.0,1
Dima Hasao,650.0,8.5,120.0,8.2,0
Kamrup,55.0,0.8,12.0,14.2,1
Majuli,85.0,0.2,0.0,16.5,1
```

* **Topographic Wetness Index (TWI):** Defined as $\text{TWI} = \ln\left(\frac{a}{\tan \beta}\right)$, where $a$ is upslope contributing drainage area and $\beta$ is local terrain slope. High TWI values ($\ge 15$) denote natural depression basins that pool water rapidly.
* **Distance to Main Brahmaputra Stem:** Geodesic distance in kilometers measuring exposure to trunk-river backwater effects.
* **Terrain Slope:** Flat floodplain districts ($\le 0.5^\circ$) drain slowly, whereas steep piedmont districts ($\ge 5^\circ$) experience rapid flash runoff.

---

## 5. Physical Catchment & Hydrodynamic Feature Taxonomy

We transformed raw daily weather into **72 engineered features** across 7 physical categories:

### 1. Multi-Scale Precipitation Memory
* **Lags & Windows:** `precipitation_mm`, `rain_1d`, `rain_2d`, `rain_3d`, `rain_5d`, `rain_7d`, `rain_10d`, `rain_14d`, `rain_30d`.
* **Peak Storm Intensity:** `rain_max_3d`, `rain_max_7d`, `rain_max_14d` (identifies cloudburst burstiness).
* **Antecedent Precipitation Index (API):** Models decaying soil water retention:
  $$\text{API}_t = P_t + 0.88 \cdot \text{API}_{t-1}$$

### 2. Tributary Catchment Routing
Water entering Assam originates in the high catchments of Bhutan, Tibet, and Arunachal Pradesh. We clustered feeder districts into distinct sub-basins:
* `Subansiri_Siang`: Dhemaji, Lakhimpur, Biswanath
* `Upper_Dibang_Lohit`: Tinsukia, Dibrugarh, Charaideo, Sivasagar
* `Manas_Beki_Basin`: Baksa, Barpeta, Chirang, Bongaigaon (Bhutan waters)
* `Jia_Bharali_Basin`: Sonitpur, Biswanath, Darrang
* `Barak_Basin`: Cachar, Karimganj, Hailakandi, Dima Hasao

Features generated:
* `tributary_inflow_lag1`: 24-hour lagged inflow from tributary mouths.
* `tributary_inflow_cum7` & `_cum14`: 7-day and 14-day cumulative volume entering through that specific river gate.

### 3. Spatial River Adjacency Network
Floods propagate downstream. Each district tracks whether its immediate upstream river neighbor flooded yesterday:
* `upstream_neighbor_flooded_yesterday` $\in \{0, 1\}$
* E.g., Lakhimpur tracks Dhemaji; Morigaon tracks Nagaon; Kamrup tracks Kamrup Metro.

### 4. Himalayan Glacial Snowmelt & River Stage Proxies
* `upstream_snowmelt_lag_2d` & `_cum_14d`: High-altitude snowpack melt volume routed with a 48-hour hydrodynamic delay.
* `upstream_total_runoff_inflow_7d`: Combined surface ($SRO$) and subsurface ($SSRO$) runoff.
* `river_stage_proxy`: Moving hydraulic proxy of effective channel water depth:
  $$\text{Stage Proxy}_t = 0.5 \cdot \text{Runoff}_{7d} + 0.3 \cdot \text{Rain}_{14d} + 0.2 \cdot \text{Snowmelt}_{14d}$$
* `bankfull_capacity_ratio`: Ratio of current routed flow to estimated channel carrying capacity.
* `channel_overflow_trigger`: Binary indicator ($\mathbf{1}_{(\text{Bankfull Ratio} > 1.25)}$).

### 5. Multi-Layer Soil Moisture Physics
Utilizing ECMWF four-layer vertical soil profile:
* `soil_moisture_layer_1` ($0–7\text{ cm}$), `layer_2` ($7–28\text{ cm}$), `layer_3` ($28–100\text{ cm}$), `layer_4` ($100–289\text{ cm}$).
* `soil_moisture_mean`: Weighted vertical column saturation.
* `soil_moisture_layer_1_diff_3d`: Topsoil rate of wetting/drying.
* `runoff_excess_potential`: Horton infiltration excess:
  $$\text{Excess} = \max\left(0, \text{Rain}_{1d} \times \text{Saturation Ratio} - 12.0\text{ mm}\right)$$

### 6. Atmospheric & Seasonality Encodings
* `convective_cloudburst_potential`: High humidity and rapid pressure drop proxy.
* `relative_humidity_pct`, `vpd_kpa`, `wind_speed`, `temperature_c`, `pressure_hpa`.
* `sin_doy`, `cos_doy`: Cyclical day-of-year harmonic encodings ($\sin(2\pi \cdot \text{DOY}/365)$).
* `is_monsoon`: Active monsoon indicator (June 1 to September 30).

---

## 6. Strict Zero-Leakage Target Construction

To ensure machine learning models can be deployed operationally, **targets are constructed strictly in the future ($t+1$) without lookahead bias**:

```
Timeline:      [ Day t-1 ]          [ Day t (Today) ]          [ Day t+1 (Tomorrow) ]
Data Used:     Antecedent rain,    Current rain, API,          TARGET PREDICTED:
               Soil moisture lag   Tributary inflow, stage     P(Flood_{t+1} = 1)
```

1. **`flood_same_day` ($t$):** Observed ground truth for the current day.
2. **`flood_lag_1d` ($t-1$) & `flood_lag_2d` ($t-2$):** Past state autoregressive memory.
3. **`flood_next_day` ($t+1$):** Primary operational forecasting target.
4. **`flood_day_plus_2` ($t+2$) & `flood_day_plus_3` ($t+3$):** Extended multi-day horizon targets.
5. **Onset Genesis Target (Model 2 Specific):**
   $$\text{Onset}_{t+1} = \mathbf{1}_{(\text{flood\_lag\_1d} = 0 \;\land\; \text{flood\_next\_day} = 1)}$$
   *Evaluated exclusively on days that are currently dry, forcing the algorithm to detect new flood genesis rather than simple state persistence.*

---

## 7. Ground River Gauge Telemetry Fusion (India-WRIS / CWC)

To evaluate the impact of real physical ground sensors, we interfaced with the **Ministry of Jal Shakti’s India-WRIS portal** and harvested hourly river water stage readings:

* **Station:** `ESTL303` — **NT Road Crossing (Jia Bharali River)**, Sonitpur District ($26.81^\circ\text{N}, 92.88^\circ\text{E}$).
* **Temporal Span:** 2019 to 2023 monsoon seasons (**7,916 raw hourly observations** aggregated to daily).
* **Cleaning & Filtering:**
  * Raw telemetry contained transient electrical spikes (values $>100\text{ m}$ or $<0\text{ m}$).
  * Filtered to physically valid river stage bounds for the Jia Bharali ($70.0\text{ m} \le H \le 85.0\text{ m}$).
* **Features Derived:**
  * `cwc_gauge_wl_mean`: Daily average water level in meters above sea level.
  * `cwc_gauge_wl_diff_1d`: Daily rate of river rise ($dH/dt$, in $\text{m/day}$).
  * `cwc_gauge_wl_diff_3d`: 3-day upstream flood wave accumulation.
  * `cwc_above_danger_level`: Binary indicator for crossing the official CWC **77.0 m Danger Level** (56 days breached during the test era).

---

## 8. Summary of Processed Artifacts in the Repository

| File Path | Description | Shape / Size |
| :--- | :--- | :--- |
| `data/processed/district_coordinates.csv` | 33 Assam district centroids and nearest ERA5-Land grid coordinates. | 33 rows $\times$ 7 cols |
| `data/processed/flood_inventory_assam_cleaned.csv` | Cleaned, normalized daily district-level flood instances (1967–2023). | 687,027 rows |
| `data/processed/era5_land_daily.csv` | Daily aggregated ERA5-Land meteorological and hydrological observations. | 687,027 rows $\times$ 19 cols |
| `data/processed/era5_land_flood_features.csv` | Full dataset with 72 engineered features, sub-basin lags, and $t+1$ targets. | 687,027 rows $\times$ 72 cols (~400 MB) |
| `data/processed/cwc_sonitpur_daily_wl.csv` | Processed CWC daily ground water level telemetry, $dH/dt$, and danger breach flags. | 310 daily monsoon observations |
| `data/raw/indiawris_sonitpur_cwc_raw.csv` | Raw downloaded JSON response from India-WRIS API. | 7,916 records $\times$ 23 cols |

---

## 9. Verification & Data Integrity Checklist

- [x] **No Future Leakage:** All rolling windows, lags, and decay functions use backward-looking intervals (`shift(1)`, `rolling(..., closed='left')`).
- [x] **Complete Spatial Coverage:** Every single one of the 33 Assam districts has continuous daily coverage without missing calendar dates from 1967 through 2023.
- [x] **Out-of-Time Separation:** Models train on 2000–2017 and are evaluated strictly on future years (2018–2023).
- [x] **Physical Realism:** Infiltration excess, Antecedent Precipitation Index, and stage proxies follow established hydrological equations (Horton, Linsley decay).
