"""
Inference and Real-time Risk Prediction Utility for Assam Flood Prediction.
Loads the trained calibrated models and calculates next-day conditional flood probabilities.
"""
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from src.config import (
    MODELS_DIR,
    ASSAM_DISTRICT_PROFILES,
    DISTRICT_RIVER_NETWORK,
)
from src.model_trainer import FEATURE_COLUMNS, EnsemblePredictor

class AssamFloodPredictor:
    def __init__(self, model_name="ensemble"):
        if model_name.lower() == "ensemble":
            model_path = MODELS_DIR / "ensemble_calibrated.joblib"
        elif model_name.lower() == "onset":
            model_path = MODELS_DIR / "onset_alarm_calibrated.joblib"
        else:
            model_path = MODELS_DIR / f"{model_name.lower()}_calibrated.joblib"
            
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path}. Train models first.")
        self.model = joblib.load(model_path)
        self.model_name = model_name
        
    def predict_district_flood_probability(self, district, weather_dict):
        """
        Predict conditional next-day flood risk P(Flood_{t+1}) for a given Assam district.
        """
        if district not in ASSAM_DISTRICT_PROFILES:
            raise ValueError(f"Unknown Assam district: {district}. Must be one of {list(ASSAM_DISTRICT_PROFILES.keys())}")
            
        lat, lon, elev, slope, dist_river, twi, is_fp = ASSAM_DISTRICT_PROFILES[district]
        sub_basin, upstream_neighbor = DISTRICT_RIVER_NETWORK.get(district, ('Middle_Brahmaputra', 'Kamrup'))
        
        rain = weather_dict.get('precipitation_mm', 0.0)
        rain_7d = weather_dict.get('rain_7d', rain * 4)
        rain_14d = weather_dict.get('rain_14d', rain_7d * 1.5)
        rain_30d = weather_dict.get('rain_30d', rain_14d * 1.5)
        
        sm1 = weather_dict.get('soil_moisture_layer_1', 0.38)
        sm_mean = weather_dict.get('soil_moisture_mean', sm1)
        sat_ratio = np.clip(sm_mean / 0.45, 0.2, 1.5)
        
        up_cum7 = weather_dict.get('upstream_cum_rain_7d', rain_7d * 1.2)
        up_cum14 = weather_dict.get('upstream_cum_rain_14d', rain_14d * 1.2)
        api = weather_dict.get('antecedent_precipitation_index', rain_7d * 0.7)
        
        smlt = weather_dict.get('snowmelt_mm', 2.5 if lat > 26.5 else 0.0)
        smlt_cum14 = weather_dict.get('upstream_snowmelt_cum_14d', smlt * 10)
        
        sro = weather_dict.get('surface_runoff_mm', max(0.0, rain * sat_ratio - 10.0))
        ssro = weather_dict.get('subsurface_runoff_mm', 5.0)
        total_inflow = sro + ssro + smlt
        
        stage_proxy = weather_dict.get('river_stage_proxy', total_inflow * 0.8)
        bankfull = weather_dict.get('bankfull_capacity_ratio', np.clip(stage_proxy / 15.0, 0.1, 1.5))
        
        input_data = {
            'precipitation_mm': rain,
            'rain_1d': weather_dict.get('rain_1d', rain * 0.8),
            'rain_2d': weather_dict.get('rain_2d', rain * 0.6),
            'rain_3d': weather_dict.get('rain_3d', rain * 2.0),
            'rain_5d': weather_dict.get('rain_5d', rain * 3.0),
            'rain_7d': rain_7d,
            'rain_10d': weather_dict.get('rain_10d', rain_7d * 1.3),
            'rain_14d': rain_14d,
            'rain_30d': rain_30d,
            'rain_max_3d': weather_dict.get('rain_max_3d', rain),
            'rain_max_7d': weather_dict.get('rain_max_7d', rain),
            'rain_max_14d': weather_dict.get('rain_max_14d', rain),
            'antecedent_precipitation_index': api,
            'tributary_inflow_lag1': weather_dict.get('tributary_inflow_lag1', rain * 1.1),
            'tributary_inflow_cum7': weather_dict.get('tributary_inflow_cum7', rain_7d * 1.1),
            'tributary_inflow_cum14': weather_dict.get('tributary_inflow_cum14', rain_14d * 1.1),
            'upstream_neighbor_flooded_yesterday': weather_dict.get('upstream_neighbor_flooded_yesterday', 0),
            'upstream_snowmelt_lag_2d': smlt,
            'upstream_snowmelt_cum_14d': smlt_cum14,
            'upstream_total_runoff_inflow_3d': total_inflow * 2.5,
            'upstream_total_runoff_inflow_7d': total_inflow * 5.0,
            'upstream_total_runoff_inflow_14d': total_inflow * 10.0,
            'river_stage_proxy': stage_proxy,
            'bankfull_capacity_ratio': bankfull,
            'channel_overflow_trigger': bankfull * sro,
            'convective_cloudburst_potential': weather_dict.get('convective_cloudburst_potential', rain * 0.8),
            'peak_3h_rainfall_est': weather_dict.get('peak_3h_rainfall_est', rain * 0.65),
            'elevation_m': elev,
            'slope_deg': slope,
            'dist_to_brahmaputra_km': dist_river,
            'twi_index': twi,
            'is_floodplain': is_fp,
            'latitude': lat,
            'longitude': lon,
            'soil_moisture_layer_1': sm1,
            'soil_moisture_layer_2': weather_dict.get('soil_moisture_layer_2', sm1 * 0.95),
            'soil_moisture_layer_3': weather_dict.get('soil_moisture_layer_3', sm1 * 0.90),
            'soil_moisture_layer_4': weather_dict.get('soil_moisture_layer_4', sm1 * 0.85),
            'soil_moisture_mean': sm_mean,
            'soil_moisture_layer_1_diff_3d': weather_dict.get('soil_moisture_layer_1_diff_3d', 0.02),
            'soil_saturation_ratio': sat_ratio,
            'runoff_excess_potential': max(0.0, rain * sat_ratio - 12.0),
            'soil_temperature_1_c': weather_dict.get('soil_temperature_1_c', 26.5),
            'temperature_c': weather_dict.get('temperature_c', 27.0),
            'dewpoint_c': weather_dict.get('dewpoint_c', 25.0),
            'pressure_hpa': weather_dict.get('pressure_hpa', 1004.0),
            'wind_speed': weather_dict.get('wind_speed', 3.0),
            'relative_humidity_pct': weather_dict.get('relative_humidity_pct', 88.0),
            'vpd_kpa': weather_dict.get('vpd_kpa', 0.4),
            'sin_doy': weather_dict.get('sin_doy', 0.8),
            'cos_doy': weather_dict.get('cos_doy', -0.6),
            'is_monsoon': weather_dict.get('is_monsoon', 1),
            'flood_lag_1d': weather_dict.get('flood_lag_1d', 0),
            'flood_lag_2d': weather_dict.get('flood_lag_2d', 0),
        }
        
        # Determine expected feature vector format
        if hasattr(self.model, 'n_features_in_'):
            expected_n = self.model.n_features_in_
            if expected_n == len(FEATURE_COLUMNS):
                df_in = pd.DataFrame([input_data])[FEATURE_COLUMNS]
            else:
                onset_cols = [c for c in FEATURE_COLUMNS if 'flood_lag' not in c]
                df_in = pd.DataFrame([input_data])[onset_cols]
        else:
            df_in = pd.DataFrame([input_data])[FEATURE_COLUMNS]
            
        prob = float(self.model.predict_proba(df_in)[0, 1])
        
        if prob < 0.15:
            risk_level = "Low Risk"
            alert_color = "Green"
        elif prob < 0.40:
            risk_level = "Moderate Watch"
            alert_color = "Yellow"
        elif prob < 0.70:
            risk_level = "High Warning"
            alert_color = "Orange"
        else:
            risk_level = "Severe Emergency"
            alert_color = "Red"
            
        return {
            "district": district,
            "coordinates": (lat, lon),
            "predicted_flood_probability": round(prob, 4),
            "probability_pct": f"{prob*100:.1f}%",
            "risk_level": risk_level,
            "alert_color": alert_color
        }

if __name__ == "__main__":
    predictor = AssamFloodPredictor('ensemble')
    test_scenario = {
        'precipitation_mm': 95.0,
        'rain_7d': 320.0,
        'soil_moisture_layer_1': 0.48,
        'antecedent_precipitation_index': 180.0,
    }
    result = predictor.predict_district_flood_probability("Dhemaji", test_scenario)
    print("Inference Result:", result)
