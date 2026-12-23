"""
Inventory Cleaner module for processing and auditing the India Flood Inventory for Assam.
"""
import re
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from src.config import (
    INVENTORY_FILE,
    CLEANED_INVENTORY_FILE,
    DISTRICT_COORDS_FILE,
    ASSAM_DISTRICT_CENTROIDS,
    DISTRICT_NAME_ALIASES,
)

def parse_flexible_date(date_str):
    """Safely parse various date string formats."""
    if pd.isna(date_str) or str(date_str).strip() == '':
        return pd.NaT
    date_str = str(date_str).strip()
    # Remove time component if present
    if ' ' in date_str:
        date_str = date_str.split(' ')[0]
    
    # Try multiple formats
    for fmt in ('%d-%m-%Y', '%Y-%m-%d', '%d/%m/%Y', '%Y/%m/%d', '%m/%d/%Y', '%d-%b-%Y'):
        try:
            return pd.to_datetime(date_str, format=fmt)
        except (ValueError, TypeError):
            continue
    try:
        return pd.to_datetime(date_str, dayfirst=True)
    except Exception:
        return pd.NaT

def generate_district_coordinates():
    """Generate and save the district coordinate mapping to CSV."""
    records = []
    for district, (lat, lon) in sorted(ASSAM_DISTRICT_CENTROIDS.items()):
        era5_lat = round(lat, 1)
        era5_lon = round(lon, 1)
        records.append({
            "district": district,
            "latitude": lat,
            "longitude": lon,
            "era5_latitude": era5_lat,
            "era5_longitude": era5_lon
        })
    df_coords = pd.DataFrame(records)
    df_coords.to_csv(DISTRICT_COORDS_FILE, index=False)
    print(f"Saved {len(df_coords)} district coordinate mappings to {DISTRICT_COORDS_FILE}")
    return df_coords

def clean_and_normalize_districts(raw_text):
    """
    Parse, split, normalize and resolve district names from messy inventory strings.
    Handles typos, multi-district lists, conjunctions, and alias mappings.
    """
    if pd.isna(raw_text) or str(raw_text).strip() == '':
        return []
    
    raw = str(raw_text).strip()
    # Replace common conjunctions / typos with commas
    raw = re.sub(r'\s+amd\s+', ', ', raw, flags=re.IGNORECASE)
    raw = re.sub(r'\s+and\s+', ', ', raw, flags=re.IGNORECASE)
    raw = re.sub(r';', ',', raw)
    
    # Handle composite cases like "Kokrajhar Darrang"
    raw = re.sub(r'\bKokrajhar\s+Darrang\b', 'Kokrajhar, Darrang', raw, flags=re.IGNORECASE)

    # If generic "14 districts of Assam" or "21 districts of Assam", return all known districts
    if re.search(r'\d+\s+districts\s+of\s+assam', raw, flags=re.IGNORECASE) or 'all districts' in raw.lower():
        return list(ASSAM_DISTRICT_CENTROIDS.keys())
    
    parts = [p.strip() for p in raw.split(',') if p.strip()]
    resolved_districts = set()
    
    for part in parts:
        clean_part = part.strip()
        lower_part = clean_part.lower()
        
        # Check alias mapping
        if lower_part in DISTRICT_NAME_ALIASES:
            clean_part = DISTRICT_NAME_ALIASES[lower_part]
        
        # Exact case-insensitive match against official centroids
        matched = False
        for official_name in ASSAM_DISTRICT_CENTROIDS.keys():
            if lower_part == official_name.lower():
                resolved_districts.add(official_name)
                matched = True
                break
        
        if not matched:
            # Partial / substring match
            for official_name in ASSAM_DISTRICT_CENTROIDS.keys():
                if official_name.lower() in lower_part or lower_part in official_name.lower():
                    resolved_districts.add(official_name)
                    matched = True
                    break
                    
    return list(resolved_districts)

def process_flood_inventory(inventory_path=INVENTORY_FILE):
    """
    Load and process the flood inventory:
    - Filter to Assam
    - Parse dates safely
    - Normalize districts
    - Expand multi-day flood intervals into daily records (district x date)
    - Save clean intermediate dataset
    """
    print(f"Loading flood inventory from {inventory_path}...")
    df = pd.read_csv(inventory_path, low_memory=False)
    
    # Filter Assam records
    assam_mask = df['State'].astype(str).str.strip().str.lower() == 'assam'
    assam_df = df[assam_mask].copy()
    print(f"Found {len(assam_df)} Assam flood records out of {len(df)} total records.")
    
    # Parse Start and End Dates
    assam_df['start_date_parsed'] = assam_df['Start Date'].apply(parse_flexible_date)
    assam_df['end_date_parsed'] = assam_df['End Date'].apply(parse_flexible_date)
    
    # If end date is missing or before start date, default end date to start date
    assam_df['end_date_parsed'] = assam_df.apply(
        lambda row: row['start_date_parsed'] if pd.isna(row['end_date_parsed']) or row['end_date_parsed'] < row['start_date_parsed'] else row['end_date_parsed'],
        axis=1
    )
    
    # Parse and explode districts
    daily_flood_records = []
    
    for _, row in assam_df.iterrows():
        s_date = row['start_date_parsed']
        e_date = row['end_date_parsed']
        if pd.isna(s_date):
            continue
            
        districts = clean_and_normalize_districts(row['Districts'])
        if not districts:
            # Fallback to Location column if available
            districts = clean_and_normalize_districts(row.get('Location', ''))
            
        if not districts:
            continue
            
        # Generate daily dates for the duration of the event
        date_range = pd.date_range(start=s_date, end=e_date, freq='D')
        
        for district in districts:
            for d in date_range:
                daily_flood_records.append({
                    'district': district,
                    'date': d.strftime('%Y-%m-%d'),
                    'year': d.year,
                    'month': d.month,
                    'flood_event': 1,
                    'uei': row.get('UEI', ''),
                    'event_source': row.get('Event Source', ''),
                    'severity': row.get('Severity', np.nan)
                })
                
    df_daily_floods = pd.DataFrame(daily_flood_records)
    
    # Remove duplicate district-date flood entries
    if not df_daily_floods.empty:
        df_daily_floods = df_daily_floods.drop_duplicates(subset=['district', 'date']).sort_values(by=['date', 'district'])
    
    print(f"Generated {len(df_daily_floods)} unique daily district-level flood event instances.")
    df_daily_floods.to_csv(CLEANED_INVENTORY_FILE, index=False)
    print(f"Saved cleaned inventory to {CLEANED_INVENTORY_FILE}")
    
    # Generate district coordinates CSV as required
    generate_district_coordinates()
    
    return df_daily_floods

if __name__ == "__main__":
    df_floods = process_flood_inventory()
    print("District distribution of flood events:")
    print(df_floods['district'].value_counts())
