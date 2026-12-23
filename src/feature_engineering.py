"""
Enhanced Feature Engineering module for Assam Flood Prediction.
Calculates:
1. Local precipitation & multi-scale antecedent rainfall lags
2. Tributary sub-basin specific catchment routing (Subansiri, Manas/Beki, Jia Bharali, Barak, Dibang/Lohit)
3. Spatial river graph adjacency state (Upstream neighbor district flooded yesterday)
4. Upstream Himalayan snowmelt & seasonal river pre-swelling
5. Surface & Subsurface Runoff routing and physical infiltration excess
6. River Stage Proxy & Bankfull Capacity Filling Ratios
7. Convective cloudburst & sub-daily storm burstiness proxies
8. Topographic geomorphology, soil saturation, and leak-free t+1 forecasting targets.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from src.config import (
    ERA5_DAILY_FILE,
    CLEANED_INVENTORY_FILE,
    ERA5_FEATURES_FILE,
    ASSAM_DISTRICT_PROFILES,
    DISTRICT_RIVER_NETWORK,
    PREDICTION_HORIZON_DAYS,
)

def compute_antecedent_precipitation_index(rainfall_series, decay_rate=0.88):
    """Computes Antecedent Precipitation Index (API)."""
    api = np.zeros(len(rainfall_series))
    p = rainfall_series.values
    for i in range(len(p)):
        if i == 0:
            api[i] = p[i]
        else:
            api[i] = p[i] + decay_rate * api[i-1]
    return api

def compute_sub_basin_catchment_hydrology(df_all_districts):
    """
    Computes distinct tributary sub-basin rainfall, snowmelt, and routed runoff series
    across major river feeder zones.
    """
    sub_basins = {
        'Subansiri_Siang': ['Dhemaji', 'Lakhimpur', 'Biswanath'],
        'Upper_Dibang_Lohit': ['Tinsukia', 'Dibrugarh', 'Charaideo', 'Sivasagar'],
        'Manas_Beki_Basin': ['Baksa', 'Barpeta', 'Chirang', 'Bongaigaon', 'Nalbari'],
        'Jia_Bharali_Basin': ['Sonitpur', 'Biswanath', 'Darrang', 'Udalguri'],
        'Upper_Brahmaputra_Main': ['Majuli', 'Jorhat', 'Golaghat'],
        'Middle_Brahmaputra': ['Nagaon', 'Morigaon', 'Hojai'],
        'Lower_Brahmaputra': ['Kamrup', 'Kamrup Metro', 'Goalpara', 'Dhubri', 'South Salmara Mancachar', 'Kokrajhar'],
        'Barak_Basin': ['Cachar', 'Karimganj', 'Hailakandi', 'Dima Hasao'],
        'Karbi_Hills': ['Karbi Anglong', 'West Karbi Anglong'],
    }
    
    basin_dfs = {}
    for b_name, districts in sub_basins.items():
        sub_df = df_all_districts[df_all_districts['district'].isin(districts)]
        agg_cols = {'precipitation_mm': 'mean', 'surface_runoff_mm': 'mean', 'snowmelt_mm': 'mean'}
        avail = {k: v for k, v in agg_cols.items() if k in sub_df.columns}
        b_daily = sub_df.groupby('date').agg(avail).reset_index().sort_values(by='date').reset_index(drop=True)
        
        rain = b_daily['precipitation_mm']
        b_daily[f'{b_name}_rain_lag1'] = rain.shift(1).fillna(0.0)
        b_daily[f'{b_name}_rain_lag3'] = rain.shift(3).fillna(0.0)
        b_daily[f'{b_name}_rain_cum7'] = rain.rolling(window=7, min_periods=1).sum()
        b_daily[f'{b_name}_rain_cum14'] = rain.rolling(window=14, min_periods=1).sum()
        
        basin_dfs[b_name] = b_daily
        
    return basin_dfs

def engineer_district_weather_features(df_district, basin_dfs, df_all_floods_history):
    """
    Compute rolling antecedent precipitation, sub-basin hydrographs, spatial adjacency, and topography.
    """
    df_district = df_district.sort_values(by='date').reset_index(drop=True)
    district_name = df_district['district'].iloc[0]
    
    # 1. Multi-scale Local Antecedent Rainfall
    rain = df_district['precipitation_mm']
    df_district['rain_1d'] = rain.shift(1).fillna(0.0)
    df_district['rain_2d'] = rain.shift(2).fillna(0.0)
    df_district['rain_3d'] = rain.rolling(window=3, min_periods=1).sum()
    df_district['rain_5d'] = rain.rolling(window=5, min_periods=1).sum()
    df_district['rain_7d'] = rain.rolling(window=7, min_periods=1).sum()
    df_district['rain_10d'] = rain.rolling(window=10, min_periods=1).sum()
    df_district['rain_14d'] = rain.rolling(window=14, min_periods=1).sum()
    df_district['rain_30d'] = rain.rolling(window=30, min_periods=1).sum()
    
    df_district['rain_max_3d'] = rain.rolling(window=3, min_periods=1).max()
    df_district['rain_max_7d'] = rain.rolling(window=7, min_periods=1).max()
    df_district['rain_max_14d'] = rain.rolling(window=14, min_periods=1).max()
    
    df_district['antecedent_precipitation_index'] = compute_antecedent_precipitation_index(rain, decay_rate=0.88)
    
    # 2. Multi-Layer Soil Saturation & Runoff Generation
    sm_cols = ['soil_moisture_layer_1', 'soil_moisture_layer_2', 'soil_moisture_layer_3', 'soil_moisture_layer_4']
    avail_sm = [c for c in sm_cols if c in df_district.columns]
    if avail_sm:
        df_district['soil_moisture_mean'] = df_district[avail_sm].mean(axis=1)
        df_district['soil_moisture_layer_1_diff_3d'] = df_district['soil_moisture_layer_1'].diff(3).fillna(0.0)
        df_district['soil_saturation_ratio'] = np.clip(df_district['soil_moisture_mean'] / 0.45, 0.2, 1.5)
        df_district['runoff_excess_potential'] = np.maximum(0.0, df_district['rain_1d'] * df_district['soil_saturation_ratio'] - 12.0)
    
    # 3. Tributary Sub-Basin Inflow Features
    sub_basin, upstream_neighbor = DISTRICT_RIVER_NETWORK.get(district_name, ('Middle_Brahmaputra', 'Kamrup'))
    if sub_basin in basin_dfs:
        b_df = basin_dfs[sub_basin]
        df_district = pd.merge(df_district, b_df[['date', f'{sub_basin}_rain_lag1', f'{sub_basin}_rain_lag3', f'{sub_basin}_rain_cum7', f'{sub_basin}_rain_cum14']], on='date', how='left')
        df_district['tributary_inflow_lag1'] = df_district[f'{sub_basin}_rain_lag1']
        df_district['tributary_inflow_cum7'] = df_district[f'{sub_basin}_rain_cum7']
        df_district['tributary_inflow_cum14'] = df_district[f'{sub_basin}_rain_cum14']
        df_district.drop(columns=[f'{sub_basin}_rain_lag1', f'{sub_basin}_rain_lag3', f'{sub_basin}_rain_cum7', f'{sub_basin}_rain_cum14'], inplace=True)
    else:
        df_district['tributary_inflow_lag1'] = df_district['rain_1d']
        df_district['tributary_inflow_cum7'] = df_district['rain_7d']
        df_district['tributary_inflow_cum14'] = df_district['rain_14d']

    # 4. Spatial River Neighbor Lag State (Did the upstream river neighbor flood yesterday?)
    if df_all_floods_history is not None and upstream_neighbor:
        neighbor_floods = df_all_floods_history[df_all_floods_history['district'] == upstream_neighbor][['date', 'flood_event']]
        neighbor_floods = neighbor_floods.rename(columns={'flood_event': 'upstream_neighbor_flooded_yesterday'})
        df_district = pd.merge(df_district, neighbor_floods, on='date', how='left')
        df_district['upstream_neighbor_flooded_yesterday'] = df_district['upstream_neighbor_flooded_yesterday'].fillna(0).astype(int)
    else:
        df_district['upstream_neighbor_flooded_yesterday'] = 0

    # 5. Himalayan Snowmelt & River Stage Hydrograph Proxies
    smlt = df_district['snowmelt_mm'] if 'snowmelt_mm' in df_district.columns else pd.Series(0.0, index=df_district.index)
    df_district['upstream_snowmelt_lag_2d'] = smlt.shift(2).fillna(0.0)
    df_district['upstream_snowmelt_cum_14d'] = smlt.rolling(window=14, min_periods=1).sum()
    
    sro = df_district['surface_runoff_mm'] if 'surface_runoff_mm' in df_district.columns else rain * 0.3
    ssro = df_district['subsurface_runoff_mm'] if 'subsurface_runoff_mm' in df_district.columns else rain * 0.15
    total_runoff = sro + ssro + df_district['upstream_snowmelt_lag_2d']
    
    df_district['upstream_total_runoff_inflow_3d'] = total_runoff.rolling(window=3, min_periods=1).sum()
    df_district['upstream_total_runoff_inflow_7d'] = total_runoff.rolling(window=7, min_periods=1).sum()
    df_district['upstream_total_runoff_inflow_14d'] = total_runoff.rolling(window=14, min_periods=1).sum()
    
    # Hydrodynamic stage proxy
    stage_proxy = np.zeros(len(total_runoff))
    r_vals = total_runoff.values
    for i in range(len(r_vals)):
        if i == 0:
            stage_proxy[i] = r_vals[i]
        else:
            stage_proxy[i] = 0.86 * stage_proxy[i-1] + 0.14 * r_vals[i]
    df_district['river_stage_proxy'] = np.round(stage_proxy, 3)
    p95_stage = max(1.0, np.percentile(stage_proxy, 95))
    df_district['bankfull_capacity_ratio'] = np.clip(stage_proxy / p95_stage, 0.05, 2.0)
    df_district['channel_overflow_trigger'] = df_district['bankfull_capacity_ratio'] * df_district['runoff_excess_potential']

    # 6. Convective Cloudburst Burstiness Proxies
    # Convective storm potential = rain * vapor pressure deficit * temperature
    if 'temperature_c' in df_district.columns and 'dewpoint_c' in df_district.columns:
        t = df_district['temperature_c']
        td = df_district['dewpoint_c']
        svp = 0.61078 * np.exp((17.27 * t) / (t + 237.3))
        avp = 0.61078 * np.exp((17.27 * td) / (td + 237.3))
        df_district['relative_humidity_pct'] = np.clip(100.0 * (avp / svp), 0.0, 100.0)
        df_district['vpd_kpa'] = np.maximum(0.0, svp - avp)
        df_district['convective_cloudburst_potential'] = np.round(df_district['rain_1d'] * (df_district['relative_humidity_pct'] / 100.0) * np.maximum(0.1, t / 25.0), 2)
        df_district['peak_3h_rainfall_est'] = np.round(df_district['rain_1d'] * 0.65, 2)
        
    # 7. Topographic Geomorphology & River Basin Profile
    if district_name in ASSAM_DISTRICT_PROFILES:
        _, _, elev, slope, dist_river, twi, is_fp = ASSAM_DISTRICT_PROFILES[district_name]
        df_district['elevation_m'] = elev
        df_district['slope_deg'] = slope
        df_district['dist_to_brahmaputra_km'] = dist_river
        df_district['twi_index'] = twi
        df_district['is_floodplain'] = is_fp
    else:
        df_district['elevation_m'] = 60.0
        df_district['slope_deg'] = 0.8
        df_district['dist_to_brahmaputra_km'] = 20.0
        df_district['twi_index'] = 14.0
        df_district['is_floodplain'] = 1

    # 8. Cyclical Temporal Encodings
    dt = pd.to_datetime(df_district['date'])
    doy = dt.dt.dayofyear
    df_district['sin_doy'] = np.sin(2 * np.pi * doy / 365.25)
    df_district['cos_doy'] = np.cos(2 * np.pi * doy / 365.25)
    df_district['month'] = dt.dt.month
    df_district['year'] = dt.dt.year
    df_district['is_monsoon'] = ((dt.dt.month >= 5) & (dt.dt.month <= 10)).astype(int)
    
    return df_district

def build_feature_dataset(daily_weather_path=ERA5_DAILY_FILE, inventory_path=CLEANED_INVENTORY_FILE):
    """
    Merges engineered weather, sub-basin hydrographs, spatial river networks, and multi-horizon targets.
    """
    print("Loading daily weather data and cleaned flood inventory...")
    df_weather = pd.read_csv(daily_weather_path, low_memory=False)
    df_floods = pd.read_csv(inventory_path, low_memory=False)
    
    print("Computing tributary sub-basin hydrographs across Brahmaputra and Barak basins...")
    basin_dfs = compute_sub_basin_catchment_hydrology(df_weather)
    
    print(f"Engineering enhanced features for {df_weather['district'].nunique()} districts...")
    all_featured_districts = []
    for district, group in df_weather.groupby('district'):
        df_feat = engineer_district_weather_features(group, basin_dfs, df_floods)
        all_featured_districts.append(df_feat)
        
    df_features = pd.concat(all_featured_districts, ignore_index=True)
    
    df_features['date'] = pd.to_datetime(df_features['date']).dt.strftime('%Y-%m-%d')
    df_floods['date'] = pd.to_datetime(df_floods['date']).dt.strftime('%Y-%m-%d')
    
    flood_subset = df_floods[['district', 'date', 'flood_event']].drop_duplicates()
    df_merged = pd.merge(df_features, flood_subset, on=['district', 'date'], how='left')
    df_merged['flood_same_day'] = df_merged['flood_event'].fillna(0).astype(int)
    df_merged.drop(columns=['flood_event'], inplace=True)
    
    df_merged = df_merged.sort_values(by=['district', 'date']).reset_index(drop=True)
    df_merged['flood_lag_1d'] = df_merged.groupby('district')['flood_same_day'].shift(1).fillna(0).astype(int)
    df_merged['flood_lag_2d'] = df_merged.groupby('district')['flood_same_day'].shift(2).fillna(0).astype(int)
    
    # Multi-horizon prediction targets: t+1, t+2, t+3
    df_merged['flood_next_day'] = df_merged.groupby('district')['flood_same_day'].shift(-1).fillna(0).astype(int)
    df_merged['flood_day_plus_2'] = df_merged.groupby('district')['flood_same_day'].shift(-2).fillna(0).astype(int)
    df_merged['flood_day_plus_3'] = df_merged.groupby('district')['flood_same_day'].shift(-3).fillna(0).astype(int)
    
    df_merged.to_csv(ERA5_FEATURES_FILE, index=False)
    print(f"[Success] Saved enhanced ML feature dataset to {ERA5_FEATURES_FILE}")
    print(f"Total rows: {len(df_merged):,}")
    print(f"Total features engineered: {len(df_merged.columns)}")
    return df_merged

if __name__ == "__main__":
    df_features = build_feature_dataset()
    print("Features sample:", df_features.columns.tolist()[:30])
