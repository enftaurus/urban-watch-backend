import openmeteo_requests
import pandas as pd
import numpy as np
import requests_cache
from retry_requests import retry
from datetime import datetime, timezone

LAT = 17.435450
LON = 78.659851

# -----------------------------
# Setup Open-Meteo client
# -----------------------------
cache_session = requests_cache.CachedSession(".cache", expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# -----------------------------
# Air Quality API
# -----------------------------
url = "https://air-quality-api.open-meteo.com/v1/air-quality"
params = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": "us_aqi",
}

responses = openmeteo.weather_api(url, params=params)
response = responses[0]

# -----------------------------
# Extract hourly AQI data
# -----------------------------
hourly = response.Hourly()
hourly_us_aqi = hourly.Variables(0).ValuesAsNumpy()

times = pd.date_range(
    start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
    end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
    freq=pd.Timedelta(seconds=hourly.Interval()),
    inclusive="left"
)

df = pd.DataFrame({
    "Timestamp": times,
    "US_AQI": hourly_us_aqi
})

# -----------------------------
# Find CURRENT hour index
# -----------------------------
now = datetime.now(timezone.utc)
current_idx = int(np.argmin(np.abs(df["Timestamp"] - now)))

# -----------------------------
# Select NEXT 12 HOURS
# -----------------------------
next_12h_df = df.iloc[current_idx + 1 : current_idx + 13].reset_index(drop=True)

print("\n✅ US AQI – NEXT 12 HOURS FORECAST\n")
print(next_12h_df)
