"""
Resumable Copernicus CDS ERA5-Land Downloader.
Handles chunked API retrieval, progress tracking, retry logic, and manifest logging.
"""
import os
import time
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime
import cdsapi

from src.config import (
    RAW_ERA5_DIR,
    DOWNLOAD_MANIFEST_FILE,
    API_INFO_FILE,
    ERA5_BBOX,
    ERA5_VARIABLES,
    START_YEAR,
    END_YEAR,
)

def init_cds_client():
    """Initialize the CDS API client from api_info.txt or ~/.cdsapirc."""
    if API_INFO_FILE.exists():
        url, key = None, None
        with open(API_INFO_FILE, "r") as f:
            for line in f:
                if line.strip().startswith("url:"):
                    url = line.split("url:", 1)[1].strip()
                elif line.strip().startswith("key:"):
                    key = line.split("key:", 1)[1].strip()
        if url and key:
            home_rc = Path.home() / ".cdsapirc"
            with open(home_rc, "w") as f:
                f.write(f"url: {url}\nkey: {key}\n")
    return cdsapi.Client()

def load_or_create_manifest():
    """Load existing download manifest or create an empty one."""
    if DOWNLOAD_MANIFEST_FILE.exists():
        try:
            return pd.read_csv(DOWNLOAD_MANIFEST_FILE)
        except Exception:
            pass
    return pd.DataFrame(columns=[
        "region", "year", "month", "status", "file_path", 
        "download_timestamp", "file_size_bytes", "error_message"
    ])

def save_manifest(manifest_df):
    """Safely persist the manifest to CSV."""
    manifest_df.to_csv(DOWNLOAD_MANIFEST_FILE, index=False)

def download_era5_year(client, year, output_dir=RAW_ERA5_DIR, max_retries=3):
    """
    Download a full year of hourly ERA5-Land reanalysis for the Assam bounding box.
    Returns (status, filepath, file_size, error_message).
    """
    out_file = output_dir / f"era5_land_assam_{year}.nc"
    if out_file.exists() and out_file.stat().st_size > 100000:
        print(f"Year {year} already downloaded ({out_file.stat().st_size} bytes). Skipping.")
        return "SUCCESS", str(out_file), out_file.stat().st_size, ""

    request_payload = {
        'variable': ERA5_VARIABLES,
        'year': str(year),
        'month': [f"{m:02d}" for m in range(1, 13)],
        'day': [f"{d:02d}" for d in range(1, 32)],
        'time': [f"{h:02d}:00" for h in range(24)],
        'data_format': 'netcdf',
        'download_format': 'unarchived',
        'area': ERA5_BBOX,
    }

    for attempt in range(1, max_retries + 1):
        try:
            print(f"\n[CDS Request] Requesting ERA5-Land for year {year} (Attempt {attempt}/{max_retries})...")
            client.retrieve('reanalysis-era5-land', request_payload, str(out_file))
            
            if out_file.exists() and out_file.stat().st_size > 1000:
                print(f"[CDS Success] Downloaded year {year} ({out_file.stat().st_size} bytes).")
                return "SUCCESS", str(out_file), out_file.stat().st_size, ""
            else:
                raise RuntimeError("Downloaded file is empty or missing.")
        except Exception as e:
            err_msg = str(e)
            print(f"[CDS Warning] Attempt {attempt} for year {year} failed: {err_msg}")
            if attempt < max_retries:
                time.sleep(5 * attempt)
            else:
                return "FAILED", str(out_file), 0, err_msg

def run_batch_download(years=None, max_retries=3):
    """Batch downloader iterating over years with resumable manifest."""
    if years is None:
        years = list(range(START_YEAR, END_YEAR + 1))
        
    client = init_cds_client()
    manifest_df = load_or_create_manifest()
    
    print(f"Starting resumable ERA5-Land download for {len(years)} years: {years[0]} to {years[-1]}")
    
    for year in years:
        # Check manifest
        existing = manifest_df[(manifest_df['year'] == year) & (manifest_df['status'] == 'SUCCESS')]
        if not existing.empty and Path(existing.iloc[0]['file_path']).exists():
            print(f"Year {year} is already marked SUCCESS in manifest. Skipping.")
            continue
            
        status, file_path, file_size, err_msg = download_era5_year(client, year, max_retries=max_retries)
        
        # Update manifest
        new_row = {
            "region": "Assam_BBOX",
            "year": year,
            "month": "all",
            "status": status,
            "file_path": file_path,
            "download_timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "file_size_bytes": file_size,
            "error_message": err_msg
        }
        
        manifest_df = manifest_df[manifest_df['year'] != year]
        manifest_df = pd.concat([manifest_df, pd.DataFrame([new_row])], ignore_index=True)
        save_manifest(manifest_df)
        
    print(f"\nDownload batch completed. Updated manifest saved to {DOWNLOAD_MANIFEST_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resumable Copernicus CDS ERA5-Land Downloader")
    parser.add_argument("--years", type=str, default=None, help="Comma-separated years to download, e.g. 2020,2021,2022")
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    args = parser.parse_args()

    if args.years:
        years_to_download = [int(y.strip()) for y in args.years.split(",") if y.strip()]
    else:
        years_to_download = list(range(args.start_year, args.end_year + 1))

    run_batch_download(years=years_to_download)
