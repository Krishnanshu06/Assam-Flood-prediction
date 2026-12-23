import os
import numpy as np
import pandas as pd

def engineer_features():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, "..", "Northeast Dataset.csv")
    
    if not os.path.exists(input_path):
        input_path = os.path.join(script_dir, "Northeast Dataset.csv")
        
    df = pd.read_csv(input_path)
    print(f"Raw Dataset Shape: {df.shape}")

    # 1. Feature Engineering (Top High-Value Predictors)
    df["Diurnal_Temp_Range"] = (
        df["Temperature at 2 Meters Maximum (C) "] - df["Temperature at 2 Meters Minimum (C)"]
    )
    df["Precip_3Day_Sum"] = df["Precipitation Corrected (mm/day) "].rolling(window=3, min_periods=1).sum()
    df["Precip_7Day_Sum"] = df["Precipitation Corrected (mm/day) "].rolling(window=7, min_periods=1).sum()

    # 2. Prune All Low-Importance & Redundant Features
    # User requested pruning: Temperature 2m, Wind 50m, Wind_Dir_Sin/Cos, Surface Pressure
    cols_to_drop = [
        "Earth Skin Temperature (C) ",
        "Wet Bulb Temperature at 2 Meters (C)",
        "Dew/Frost Point at 2 Meters (C) ",
        "Wind Speed at 10 Meters Minimum (m/s)",
        "Wind Direction at 50 Meters (Degrees) ",
        "Temperature at 2 Meters Maximum (C) ",
        "Temperature at 2 Meters Minimum (C)",
        "Temperature at 2 Meters (C) ",              # Dropped as requested
        "Wind Speed at 50 Meters (m/s) ",            # Dropped as requested
        "Surface Pressure (kPa) "                    # Dropped as requested
    ]

    df_engineered = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    output_path = os.path.join(script_dir, "Northeast Dataset.csv")
    df_engineered.to_csv(output_path, index=False)
    
    print(f"\nStrictly Pruned Dataset Saved to: {output_path}")
    print(f"New Dataset Shape: {df_engineered.shape}")
    print(f"\nFinal High-Impact Features ({len(df_engineered.columns) - 2}):")
    feature_cols = [c for c in df_engineered.columns if c not in ["YEAR", "Flood Occurance"]]
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i}. {col}")

if __name__ == "__main__":
    engineer_features()
