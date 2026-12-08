
import os
import numpy as np
import pandas as pd

np.random.seed(42)

# Dataset settings
DAYS = 14
INTERVAL_MINUTES = 10
TOTAL_RECORDS = DAYS * 24 * 60 // INTERVAL_MINUTES

timestamps = pd.date_range(
    start="2026-10-01",
    periods=TOTAL_RECORDS,
    freq="10min"
)

time_hours = np.arange(TOTAL_RECORDS) * INTERVAL_MINUTES / 60

# Simulated environmental conditions
temperature = (
    25 + 5 * np.sin(2 * np.pi * time_hours / 24 - 1)
    + np.random.normal(0, 1, TOTAL_RECORDS)
)

air_humidity = (
    65 - 12 * np.sin(2 * np.pi * time_hours / 24 - 1)
    + np.random.normal(0, 3, TOTAL_RECORDS)
)

soil_temperature = temperature - 3 + np.random.normal(
    0, 0.5, TOTAL_RECORDS
)

temperature = np.clip(temperature, 15, 38)
air_humidity = np.clip(air_humidity, 30, 95)
soil_temperature = np.clip(soil_temperature, 12, 35)

# Simulate soil moisture
soil_moisture = np.zeros(TOTAL_RECORDS)
soil_moisture[0] = 65

for i in range(1, TOTAL_RECORDS):

    evaporation = (
        0.025 + max(temperature[i] - 20, 0) * 0.002
    )

    evaporation *= (1 - air_humidity[i] / 150)

    soil_moisture[i] = (
        soil_moisture[i - 1]
        - evaporation
        + np.random.normal(0, 0.15)
    )

    if soil_moisture[i] < 35:
        soil_moisture[i] += np.random.uniform(5, 9)

    soil_moisture[i] = np.clip(soil_moisture[i], 20, 85)

# Create dataset
df = pd.DataFrame({
    "timestamp": timestamps,
    "soil_moisture": soil_moisture,
    "temperature": temperature,
    "air_humidity": air_humidity,
    "soil_temperature": soil_temperature
})

df["soil_moisture_next"] = df["soil_moisture"].shift(-1)
df.dropna(inplace=True)

os.makedirs("data", exist_ok=True)

df.to_csv("data/historical_sensor_data.csv", index=False)

print("Historical dataset created successfully!")
print("Total records:", len(df))
print("Saved: data/historical_sensor_data.csv")
print(df.head())
