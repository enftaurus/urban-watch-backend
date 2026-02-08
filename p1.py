# ============================================================
# Imports
# ============================================================
import numpy as np
import pandas as pd
import joblib
import openmeteo_requests
import requests_cache
from retry_requests import retry
from datetime import datetime, timezone

# ============================================================
# CONFIG
# ============================================================
LAT = 17.328644
LON = 78.575302
MODEL_PATH = "aqi.pkl"

FEATURE_ORDER = [
    "Latitude", "Longitude",
    "PM2_5_ugm3", "PM10_ugm3", "CO_ugm3", "NO2_ugm3",
    "SO2_ugm3", "O3_ugm3", "Dust_ugm3", "AOD",
    "Temp_2m_C", "Humidity_Percent", "Dew_Point_C",
    "Wind_Speed_10m_kmh", "Wind_Gusts_kmh", "Wind_Dir_10m",
    "Pressure_MSL_hPa", "Cloud_Cover_Percent",
    "Hour", "Day", "Month", "Day_of_Week", "Is_Daytime"
]

# ============================================================
# Setup Open-Meteo Client
# ============================================================
cache_session = requests_cache.CachedSession(".cache", expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# ============================================================
# WEATHER FORECAST API
# ============================================================
weather_url = "https://api.open-meteo.com/v1/forecast"
weather_params = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": [
        "temperature_2m",
        "dew_point_2m",
        "wind_speed_10m",
        "wind_gusts_10m",
        "wind_direction_10m",
        "surface_pressure",
        "cloud_cover",
        "relative_humidity_2m",
        "is_day"
    ],
}

weather_resp = openmeteo.weather_api(weather_url, params=weather_params)[0]
hourly_weather = weather_resp.Hourly()

# ============================================================
# AIR QUALITY FORECAST API
# ============================================================
aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
aq_params = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": [
        "pm2_5",
        "pm10",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
        "dust",
        "ammonia",
        "aerosol_optical_depth"
    ],
}

aq_resp = openmeteo.weather_api(aq_url, params=aq_params)[0]
hourly_aq = aq_resp.Hourly()

# ============================================================
# TIME INDEX
# ============================================================
times = pd.date_range(
    start=pd.to_datetime(hourly_weather.Time(), unit="s", utc=True),
    end=pd.to_datetime(hourly_weather.TimeEnd(), unit="s", utc=True),
    freq=pd.Timedelta(seconds=hourly_weather.Interval()),
    inclusive="left"
)

now = datetime.now(timezone.utc)
current_idx = int(np.argmin(np.abs(times - now)))

# ============================================================
# BUILD NEXT 12 HOURS FEATURE SET
# ============================================================
rows = []

for idx in range(current_idx + 1, current_idx + 13):

    row = {
        "Latitude": LAT,
        "Longitude": LON,

        # Air Quality
        "PM2_5_ugm3": hourly_aq.Variables(0).ValuesAsNumpy()[idx],
        "PM10_ugm3": hourly_aq.Variables(1).ValuesAsNumpy()[idx],
        "CO_ugm3": hourly_aq.Variables(2).ValuesAsNumpy()[idx],
        "NO2_ugm3": hourly_aq.Variables(3).ValuesAsNumpy()[idx],
        "SO2_ugm3": hourly_aq.Variables(4).ValuesAsNumpy()[idx],
        "O3_ugm3": hourly_aq.Variables(5).ValuesAsNumpy()[idx],
        "Dust_ugm3": hourly_aq.Variables(6).ValuesAsNumpy()[idx],
        "AOD": hourly_aq.Variables(8).ValuesAsNumpy()[idx],

        # Weather
        "Temp_2m_C": hourly_weather.Variables(0).ValuesAsNumpy()[idx],
        "Dew_Point_C": hourly_weather.Variables(1).ValuesAsNumpy()[idx],
        "Wind_Speed_10m_kmh": hourly_weather.Variables(2).ValuesAsNumpy()[idx],
        "Wind_Gusts_kmh": hourly_weather.Variables(3).ValuesAsNumpy()[idx],
        "Wind_Dir_10m": hourly_weather.Variables(4).ValuesAsNumpy()[idx],
        "Pressure_MSL_hPa": hourly_weather.Variables(5).ValuesAsNumpy()[idx],
        "Cloud_Cover_Percent": hourly_weather.Variables(6).ValuesAsNumpy()[idx],
        "Humidity_Percent": hourly_weather.Variables(7).ValuesAsNumpy()[idx],

        # Time
        "Hour": times[idx].hour,
        "Day": times[idx].day,
        "Month": times[idx].month,
        "Day_of_Week": times[idx].weekday(),
        "Is_Daytime": int(hourly_weather.Variables(8).ValuesAsNumpy()[idx]),

        "Timestamp": times[idx]
    }

    rows.append(row)

future_df = pd.DataFrame(rows)

# ============================================================
# ENSURE ALL FEATURES EXIST + CONVERT TO NUMPY
# ============================================================
for col in FEATURE_ORDER:
    if col not in future_df.columns:
        future_df[col] = np.nan

X_future = future_df[FEATURE_ORDER].to_numpy(dtype=float)

# ============================================================
# LOAD MODEL & PREDICT
# ============================================================
model = joblib.load(MODEL_PATH)

predictions = model.predict(X_future)
future_df["Predicted_AQI"] = predictions

# ============================================================
# OUTPUT
# ============================================================
print("\n✅ NEXT 12-HOUR ML AQI FORECAST\n")
print(future_df[["Timestamp", "Predicted_AQI"]])
