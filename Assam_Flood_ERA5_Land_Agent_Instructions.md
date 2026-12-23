# Assam Flood Prediction — ERA5-Land Weather Data Agent Instructions

## Purpose

Use this specification together with the user's `India_Flood_Inventory_v3.csv` to obtain and prepare ERA5-Land weather data for an ML model that predicts flooding in Assam/Northeast India.

The agent is responsible for handling the CDS API setup, determining the correct ERA5-Land product/request format, downloading data in manageable chunks, preprocessing it, and producing a clean weather dataset that can later be joined to the flood inventory.

## 1. Flood dataset already supplied

Input file:

`India_Flood_Inventory_v3.csv`

Known schema includes:

- UEI
- Start Date
- End Date
- Duration(Days)
- Main Cause
- Location
- Districts
- State
- Latitude
- Longitude
- Severity
- Area Affected
- Human fatality
- Human injured
- Human Displaced
- Animal Fatality
- Description of Casualties/injured
- Extent of damage
- Event Source
- Event Souce ID
- District_LGD_Codes
- State_Codes

The Assam subset contains approximately 916 records.

Important: Assam flood records generally do NOT have usable latitude/longitude in the CSV. Do not invent event coordinates.

## 2. Geographic scope

Primary study region:

- North: 28.30
- South: 24.00
- West: 89.50
- East: 96.00

However, do NOT blindly request this entire area from the ERA5-Land time-series endpoint. The time-series interface has area/request limitations.

The preferred approach is district-level/point-based extraction:

Flood inventory
→ Assam district
→ representative district coordinate
→ nearest ERA5-Land grid point
→ daily weather features.

If necessary, obtain reliable Assam district centroid/representative coordinates from an authoritative geographic source. Do not fabricate coordinates.

## 3. Time period

Use the full overlap between the flood inventory and ERA5-Land:

**1967-01-01 through 2023-12-31**

The flood inventory spans 1967–2023 and ERA5-Land is available from 1950 onward.

Do not arbitrarily reduce the download to 2000–2023 unless there is a technical reason.

The agent must also prepare sensitivity/evaluation subsets where practical:

- 1967–2023
- 1980–2023
- 2000–2023
- 2010–2023

This is important because historical flood reporting density may vary substantially over time.

## 4. Preferred dataset

Use:

**Copernicus ERA5-Land**

Preferred product for the weather extraction is the ERA5-Land hourly/time-series product where appropriate.

CDS dataset identifiers may differ between the normal gridded product and time-series product. The agent MUST verify the current CDS catalogue/API documentation before constructing requests.

Do not assume an old API schema if the current CDS API requires a different request format.

## 5. Weather variables

At minimum obtain:

1. Total precipitation
2. 2m temperature
3. 2m dewpoint temperature
4. Surface pressure
5. 10m u-component of wind
6. 10m v-component of wind

Preferably also obtain:

7. Volumetric soil water layer 1
8. Volumetric soil water layer 2
9. Volumetric soil water layer 3
10. Volumetric soil water layer 4
11. Soil temperature level 1

These variables are intended to capture rainfall, atmospheric moisture, atmospheric conditions, wind, and antecedent soil saturation.

## 6. Temporal resolution

Raw ERA5-Land hourly data is acceptable/preferred if manageable.

The agent should then aggregate it into a daily district-level weather dataset.

For precipitation, correctly handle the accumulation/de-accumulation semantics of the selected ERA5-Land product. Do not simply sum values without checking the variable definition.

For other variables calculate appropriate daily statistics:

- temperature: daily mean, min, max where useful
- dewpoint: daily mean
- pressure: daily mean
- wind: derive wind speed from u/v
- soil moisture: daily mean or appropriate daily representative value
- soil temperature: daily mean
- precipitation: daily total in mm

## 7. Unit conversions

The final processed dataset should use human-readable ML-friendly units:

- temperature: °C
- dewpoint: °C
- precipitation: mm/day
- pressure: hPa
- wind speed: m/s
- soil moisture: m³/m³
- soil temperature: °C

ERA5-Land source units must be checked rather than assumed.

## 8. Critical derived features

The final daily weather dataset should include rolling/lagged precipitation features because these are likely more useful for flood prediction than raw same-day rainfall alone.

At minimum:

- rain_1d
- rain_3d
- rain_7d
- rain_14d
- rain_30d
- rain_max_3d
- rain_max_7d

Also calculate, where sensible:

- wind_speed
- dewpoint_mean
- temperature_mean
- pressure_mean
- soil_moisture_layer_1
- soil_moisture_layer_2
- soil_moisture_layer_3
- soil_moisture_layer_4

Consider an antecedent precipitation index (API) as an additional feature.

## 9. Flood prediction target

The eventual ML target is:

`flood = 0/1`

The intended formulation is preferably:

**weather through day t → flood risk on day t+1**

or another explicitly defined forecast horizon.

Avoid leakage.

Same-day weather can be used for a descriptive/event-classification experiment, but it must be clearly distinguished from genuine forecasting.

## 10. Avoid leakage

Do NOT use these flood-inventory variables as predictive features:

- End Date
- Duration(Days)
- Severity
- Area Affected
- Human fatality
- Human injured
- Human Displaced
- Animal Fatality
- damage/casualty information
- post-event satellite flood observations

These are consequences or metadata of the flood event.

The ML features should come from information available before the prediction time.

## 11. District matching

The agent should:

1. Filter the flood inventory to Assam.
2. Normalize district names.
3. Split/explode comma-separated district lists where appropriate.
4. Keep Assam districts.
5. Determine reliable representative coordinates for each district.
6. Map each district to the nearest ERA5-Land grid point.
7. Download/process weather for those points.
8. Join weather to flood labels using:
   - district
   - date

Do not use the flood event's missing/invalid coordinates.

## 12. Download strategy

Do NOT attempt one giant request.

Build a resumable downloader that:

- downloads one manageable chunk at a time
- preferably uses district + year or district + month chunks
- saves each successful chunk to disk
- checks whether a chunk already exists before downloading
- retries failed requests
- logs failures
- never loses completed downloads
- can be restarted after interruption

Example directory:

```
data/
  raw/
    era5_land/
      district_name/
        1967/
        1968/
        ...
        2023/
  processed/
    era5_land_daily.csv
    era5_land_features.csv
```

## 13. CDS authentication

The agent should NOT hard-code credentials.

Use the user's CDS API credentials through the current supported CDS authentication mechanism.

The agent should provide a clear setup message if credentials are missing.

Do not commit credentials into Git.

## 14. Current CDS API compatibility

Before downloading, inspect the current Copernicus CDS documentation and determine:

- current `cdsapi` version
- current dataset identifier
- current request parameter names
- supported output formats
- whether the time-series endpoint or gridded ERA5-Land endpoint is more appropriate
- current area limitations
- current variable names

If the current API differs from examples in this document, follow the current official CDS documentation.

## 15. Quality checks

After downloading, automatically verify:

- expected date range
- no unexpected duplicate timestamps
- missing timestamps
- missing variables
- reasonable precipitation values
- reasonable temperature values
- reasonable soil-moisture values
- correct units
- correct district assignment
- correct nearest-grid-point assignment

Produce a data audit report.

## 16. Required outputs

The agent should produce at minimum:

### A. District coordinate mapping

`district_coordinates.csv`

Columns:

- district
- latitude
- longitude
- era5_latitude
- era5_longitude

### B. Raw/download manifest

`download_manifest.csv`

Columns such as:

- district
- year/month
- request status
- file path
- download timestamp
- error message if failed

### C. Daily weather dataset

`era5_land_daily.csv`

Columns should include:

- date
- district
- latitude
- longitude
- precipitation_mm
- temperature_c
- dewpoint_c
- pressure_hpa
- u_wind
- v_wind
- wind_speed
- soil_moisture_layer_1
- soil_moisture_layer_2
- soil_moisture_layer_3
- soil_moisture_layer_4
- soil_temperature_1_c

### D. ML feature dataset

`era5_land_flood_features.csv`

Include all daily variables plus:

- rain_1d
- rain_3d
- rain_7d
- rain_14d
- rain_30d
- rain_max_3d
- rain_max_7d
- antecedent_precipitation_index if implemented

## 17. Important scientific caution

The India Flood Inventory is an event inventory, while ERA5-Land is gridded weather/reanalysis data.

The final model is therefore a district/date flood prediction model, not a pixel-level inundation segmentation model.

Do not claim that the model predicts exact flooded pixels.

Also distinguish:

- historical recorded flood frequency
- ML-predicted conditional flood probability

The ML probability should come from the trained classifier's probability output, e.g. `predict_proba()` after suitable calibration if required.

## 18. Final objective

The project objective is:

> Build an ML-based flood prediction system for Assam using historical flood events from the India Flood Inventory and meteorological/land-surface conditions from ERA5-Land. The system should transform historical events into district/date flood labels, obtain corresponding weather conditions, engineer antecedent rainfall and soil-moisture features, train several classification models, and output an interpretable probability of flooding for a future day.

## 19. Agent operating instruction

**First inspect the supplied flood CSV and the current CDS/ERA5-Land documentation. Do not start downloading blindly.**

Then:

1. Audit the flood dataset.
2. Identify all Assam districts represented.
3. Resolve reliable district coordinates.
4. Verify the current ERA5-Land API/product.
5. Build the resumable downloader.
6. Download 1967–2023 in manageable chunks.
7. Process hourly data into daily features.
8. Validate the resulting weather dataset.
9. Join weather with flood labels.
10. Produce the final ML-ready dataset.
11. Document every assumption and any missing data.
12. Only after the data pipeline is correct, proceed to model training.

If the current CDS API does not support the exact request assumed above, adapt to the current official CDS interface rather than inventing API parameters.
