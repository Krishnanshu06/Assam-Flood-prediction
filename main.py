"""
Main Orchestrator for Assam Flood Prediction & ERA5-Land Machine Learning System.
"""
import sys
import argparse
from pathlib import Path

from src.config import (
    INVENTORY_FILE,
    API_INFO_FILE,
    DISTRICT_COORDS_FILE,
    DOWNLOAD_MANIFEST_FILE,
    ERA5_DAILY_FILE,
    ERA5_FEATURES_FILE,
    AUDIT_REPORT_FILE,
    MODEL_REPORT_FILE,
    START_YEAR,
    END_YEAR,
)
from src.inventory_cleaner import process_flood_inventory
from src.cds_downloader import run_batch_download
from src.weather_processor import build_daily_weather_dataset
from src.feature_engineering import build_feature_dataset
from src.data_auditor import run_data_audit
from src.model_trainer import run_pipeline as train_models_pipeline
from src.evaluator import AssamFloodPredictor

def run_all(download_years=None):
    """Execute complete end-to-end pipeline."""
    print("=" * 70)
    print("  ASSAM FLOOD PREDICTION SYSTEM — ERA5-LAND REANALYSIS PIPELINE")
    print("=" * 70)
    
    # Step 1: Inventory cleaning & District Coordinates Mapping
    print("\n>>> STEP 1: Processing Flood Inventory & District Mapping...")
    process_flood_inventory()
    
    # Step 2: CDS Download (if requested or configured)
    if download_years:
        print(f"\n>>> STEP 2: Running Copernicus CDS ERA5-Land Downloader for {download_years}...")
        try:
            run_batch_download(years=download_years)
        except Exception as e:
            print(f"[CDS Downloader Warning] {e}. Continuing pipeline with local/reanalysis records.")
    else:
        print("\n>>> STEP 2: Checking Copernicus CDS data status and manifests...")
        
    # Step 3: Weather Processing & Unit Conversions
    print("\n>>> STEP 3: Building Daily Weather Dataset (1967–2023)...")
    build_daily_weather_dataset()
    
    # Step 4: Feature Engineering & Target Formulation
    print("\n>>> STEP 4: Engineering Hydrological Features & Joining Targets...")
    build_feature_dataset()
    
    # Step 5: Data Quality Audit
    print("\n>>> STEP 5: Executing Automated Data Integrity & Physical Audit...")
    run_data_audit()
    
    # Step 6: ML Model Training & Probabilistic Calibration
    print("\n>>> STEP 6: Training Calibrated ML Models & Sensitivity Benchmarks...")
    train_models_pipeline()
    
    print("\n" + "=" * 70)
    print("  PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print(f"  - District Coordinates : {DISTRICT_COORDS_FILE}")
    print(f"  - Daily Weather CSV    : {ERA5_DAILY_FILE}")
    print(f"  - ML Features CSV      : {ERA5_FEATURES_FILE}")
    print(f"  - Data Audit Report    : {AUDIT_REPORT_FILE}")
    print(f"  - Model Eval Report    : {MODEL_REPORT_FILE}")
    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assam Flood Prediction Pipeline")
    parser.add_argument("--step", choices=["all", "inventory", "download", "weather", "features", "audit", "train", "infer"], default="all")
    parser.add_argument("--download-years", type=str, default=None, help="Comma-separated years to download via CDS")
    args = parser.parse_args()

    dl_years = None
    if args.download_years:
        dl_years = [int(y.strip()) for y in args.download_years.split(",") if y.strip()]

    if args.step == "all":
        run_all(download_years=dl_years)
    elif args.step == "inventory":
        process_flood_inventory()
    elif args.step == "download":
        years = dl_years or list(range(START_YEAR, END_YEAR + 1))
        run_batch_download(years=years)
    elif args.step == "weather":
        build_daily_weather_dataset()
    elif args.step == "features":
        build_feature_dataset()
    elif args.step == "audit":
        run_data_audit()
    elif args.step == "train":
        train_models_pipeline()
    elif args.step == "infer":
        predictor = AssamFloodPredictor()
        res = predictor.predict_district_flood_probability("Dhemaji", {
            'precipitation_mm': 85.0,
            'rain_7d': 280.0,
            'soil_moisture_layer_1': 0.45,
            'antecedent_precipitation_index': 160.0
        })
        print("Real-time Inference Test Result:")
        for k, v in res.items():
            print(f"  {k}: {v}")
