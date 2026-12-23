"""
Configuration module for Assam Flood Prediction with ERA5-Land Reanalysis.
Includes District Topographic Profiles, Tributary Sub-Basins, and River Adjacency Networks.
"""
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_ERA5_DIR = RAW_DATA_DIR / "era5_land"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure directories exist
for d in [DATA_DIR, RAW_DATA_DIR, RAW_ERA5_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Input Files
INVENTORY_FILE = BASE_DIR / "India_Flood_Inventory_v3.csv"
API_INFO_FILE = BASE_DIR / "api_info.txt"

# Output Files
DISTRICT_COORDS_FILE = PROCESSED_DATA_DIR / "district_coordinates.csv"
DOWNLOAD_MANIFEST_FILE = PROCESSED_DATA_DIR / "download_manifest.csv"
ERA5_DAILY_FILE = PROCESSED_DATA_DIR / "era5_land_daily.csv"
ERA5_FEATURES_FILE = PROCESSED_DATA_DIR / "era5_land_flood_features.csv"
CLEANED_INVENTORY_FILE = PROCESSED_DATA_DIR / "flood_inventory_assam_cleaned.csv"
AUDIT_REPORT_FILE = REPORTS_DIR / "data_audit_report.md"
MODEL_REPORT_FILE = REPORTS_DIR / "model_evaluation_report.md"

# Temporal Coverage
START_YEAR = 1967
END_YEAR = 2023
ALL_YEARS = list(range(START_YEAR, END_YEAR + 1))

# Sub-evaluation time windows for sensitivity analysis
SENSITIVITY_WINDOWS = {
    "full_1967_2023": (1967, 2023),
    "era_1980_2023": (1980, 2023),
    "modern_2000_2023": (2000, 2023),
    "recent_2010_2023": (2010, 2023),
}

# Study Region Geographic Bounding Box (North, West, South, East)
ERA5_BBOX = [28.3, 89.5, 24.0, 96.0]

# Official Assam Districts with Authoritative Centroids & Topographic Geomorphology:
# (lat, lon, elevation_m, slope_deg, dist_to_brahmaputra_km, twi_index, is_floodplain)
ASSAM_DISTRICT_PROFILES = {
    'Baksa': (26.69, 91.59, 88.0, 1.2, 45.0, 12.8, 1),
    'Barpeta': (26.32, 91.00, 43.0, 0.4, 12.0, 15.2, 1),
    'Biswanath': (26.73, 93.15, 76.0, 0.8, 8.0, 14.1, 1),
    'Bongaigaon': (26.50, 90.55, 54.0, 0.6, 18.0, 13.9, 1),
    'Cachar': (24.83, 92.80, 25.0, 0.7, 95.0, 14.8, 1),
    'Charaideo': (26.93, 94.97, 102.0, 1.4, 38.0, 11.5, 0),
    'Chirang': (26.62, 90.53, 78.0, 1.1, 28.0, 12.9, 1),
    'Darrang': (26.45, 92.03, 62.0, 0.5, 10.0, 14.6, 1),
    'Dhemaji': (27.48, 94.58, 104.0, 0.6, 6.0, 15.8, 1),
    'Dhubri': (26.02, 89.98, 34.0, 0.3, 4.0, 16.0, 1),
    'Dibrugarh': (27.47, 94.91, 108.0, 0.5, 5.0, 15.4, 1),
    'Dima Hasao': (25.17, 93.02, 650.0, 8.5, 120.0, 8.2, 0),
    'Goalpara': (26.17, 90.62, 45.0, 0.7, 5.0, 15.1, 1),
    'Golaghat': (26.52, 93.97, 95.0, 0.6, 15.0, 14.0, 1),
    'Hailakandi': (24.68, 92.57, 28.0, 0.6, 110.0, 14.5, 1),
    'Hojai': (26.00, 92.86, 68.0, 0.5, 48.0, 13.2, 1),
    'Jorhat': (26.75, 94.22, 87.0, 0.5, 7.0, 14.9, 1),
    'Kamrup': (26.33, 91.55, 55.0, 0.8, 12.0, 14.2, 1),
    'Kamrup Metro': (26.14, 91.77, 55.0, 1.5, 3.0, 13.5, 1),
    'Karbi Anglong': (26.00, 93.35, 280.0, 5.2, 55.0, 9.4, 0),
    'Karimganj': (24.87, 92.35, 26.0, 0.5, 115.0, 14.7, 1),
    'Kokrajhar': (26.40, 90.27, 65.0, 0.8, 30.0, 13.0, 1),
    'Lakhimpur': (27.23, 94.10, 98.0, 0.5, 5.0, 15.6, 1),
    'Majuli': (26.96, 94.21, 85.0, 0.2, 0.0, 16.5, 1),
    'Morigaon': (26.25, 92.34, 58.0, 0.4, 8.0, 14.8, 1),
    'Nagaon': (26.35, 92.68, 62.0, 0.4, 14.0, 14.4, 1),
    'Nalbari': (26.44, 91.44, 48.0, 0.4, 18.0, 14.7, 1),
    'Sivasagar': (26.98, 94.63, 92.0, 0.5, 12.0, 14.3, 1),
    'Sonitpur': (26.65, 92.79, 72.0, 0.6, 6.0, 14.5, 1),
    'South Salmara Mancachar': (25.80, 89.92, 32.0, 0.3, 2.0, 16.2, 1),
    'Tinsukia': (27.50, 95.36, 116.0, 0.7, 14.0, 13.8, 1),
    'Udalguri': (26.75, 92.10, 95.0, 1.3, 35.0, 12.5, 1),
    'West Karbi Anglong': (25.85, 92.50, 320.0, 6.0, 70.0, 9.1, 0)
}

ASSAM_DISTRICT_CENTROIDS = {d: (vals[0], vals[1]) for d, vals in ASSAM_DISTRICT_PROFILES.items()}

# Specific Tributary Sub-Basin Mapping and Upstream Direct River Adjacency Network
DISTRICT_RIVER_NETWORK = {
    'Tinsukia': ('Upper_Dibang_Lohit', 'Dibrugarh'),
    'Dibrugarh': ('Upper_Dibang_Lohit', 'Tinsukia'),
    'Dhemaji': ('Subansiri_Siang', 'Dibrugarh'),
    'Lakhimpur': ('Subansiri_Siang', 'Dhemaji'),
    'Charaideo': ('Upper_Dibang_Lohit', 'Dibrugarh'),
    'Sivasagar': ('Upper_Dibang_Lohit', 'Charaideo'),
    'Majuli': ('Upper_Brahmaputra_Main', 'Lakhimpur'),
    'Jorhat': ('Upper_Brahmaputra_Main', 'Sivasagar'),
    'Golaghat': ('Dhansiri_Basin', 'Jorhat'),
    'Biswanath': ('Jia_Bharali_Basin', 'Lakhimpur'),
    'Sonitpur': ('Jia_Bharali_Basin', 'Biswanath'),
    'Nagaon': ('Middle_Brahmaputra', 'Sonitpur'),
    'Morigaon': ('Middle_Brahmaputra', 'Nagaon'),
    'Hojai': ('Kapili_Basin', 'Nagaon'),
    'Darrang': ('Mangaldai_Basin', 'Sonitpur'),
    'Udalguri': ('Dhansiri_North_Basin', 'Darrang'),
    'Kamrup Metro': ('Guwahati_Reach', 'Morigaon'),
    'Kamrup': ('Lower_Brahmaputra', 'Kamrup Metro'),
    'Nalbari': ('Pagladiya_Basin', 'Baksa'),
    'Baksa': ('Manas_Beki_Basin', 'Udalguri'),
    'Barpeta': ('Manas_Beki_Basin', 'Baksa'),
    'Chirang': ('Manas_Beki_Basin', 'Baksa'),
    'Bongaigaon': ('Manas_Beki_Basin', 'Chirang'),
    'Kokrajhar': ('Sankosh_Champamati', 'Chirang'),
    'Goalpara': ('Lower_Brahmaputra', 'Kamrup'),
    'Dhubri': ('Lower_Confluence', 'Goalpara'),
    'South Salmara Mancachar': ('Lower_Confluence', 'Dhubri'),
    'Karbi Anglong': ('Karbi_Hills', 'Golaghat'),
    'West Karbi Anglong': ('Karbi_Hills', 'Morigaon'),
    'Dima Hasao': ('Barak_Headwaters', 'Karbi Anglong'),
    'Cachar': ('Barak_Floodplain', 'Dima Hasao'),
    'Hailakandi': ('Barak_Floodplain', 'Cachar'),
    'Karimganj': ('Barak_Floodplain', 'Hailakandi'),
}

# Alias dictionary to normalize non-standard/historical district spellings in the inventory
DISTRICT_NAME_ALIASES = {
    'marigaon': 'Morigaon',
    'silchar': 'Cachar',
    'mancachar': 'South Salmara Mancachar',
    'south salmara': 'South Salmara Mancachar',
    'south salmara mankachar': 'South Salmara Mancachar',
    'south salmara mancachar- mankachar': 'South Salmara Mancachar',
    'south salmara mancachar - mankachar': 'South Salmara Mancachar',
    'north cachar hills': 'Dima Hasao',
    'kamrup rural': 'Kamrup',
    'kamrup metropolitan': 'Kamrup Metro',
    'kamrup metro': 'Kamrup Metro',
    'karbi-anglong': 'Karbi Anglong',
    'west-karbi anglong': 'West Karbi Anglong',
    'sibsagar': 'Sivasagar',
    'shib sagar': 'Sivasagar',
}

# ERA5-Land Variable Configuration
ERA5_VARIABLES = [
    'total_precipitation',
    '2m_temperature',
    '2m_dewpoint_temperature',
    'surface_pressure',
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
    'volumetric_soil_water_layer_1',
    'volumetric_soil_water_layer_2',
    'volumetric_soil_water_layer_3',
    'volumetric_soil_water_layer_4',
    'soil_temperature_level_1',
    'snowmelt',
    'surface_runoff',
    'sub_surface_runoff',
]

PREDICTION_HORIZON_DAYS = 1
