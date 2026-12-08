
import os
import numpy as np
import pandas as pd

# Reproducible simulation
np.random.seed(42)

# Dataset settings
DAYS = 14
INTERVAL_MINUTES = 10
TOTAL_RECORDS = DAYS * 24 * 60 // INTERVAL_MINUTES

# Generate timestamps
timestamps = pd.date_range(
    start="2026-10-01",
    periods=TOTAL_RECORDS,
    freq="10min"
)

# Generate environmental conditions
time_hours = np.arange(TOTAL_RECORDS) * INTERVAL_MINUTES / 60

temperature = (
    25
    + 5 * np.sin(2 * np.pi * time_hours / 24 - 1)
    + np.random.normal(0, 1, TOTAL_RECORDS)
)

air_humidity = (
    65
    - 12 * np.sin(2 * np.pi * time_hours / 24 - 1)
    + np.random.normal(0, 3, TOTAL_RECORDS)
)

soil_temperature = (
    temperature - 3
    + np.random.normal(0, 0.5, TOTAL_RECORDS)
)

# Keep values within realistic ranges
temperature = np.clip(temperature, 15, 38)
air_humidity = np.clip(air_humidity, 30, 95)
soil_temperature = np.clip(soil_temperature, 12, 35)

# Simulate soil moisture changes
soil_moisture = np.zeros(TOTAL_RECORDS)
soil_moisture[0] = 65

for i in range(1, TOTAL_RECORDS):

    # Natural moisture loss
    evaporation = (
        0.025
        + max(temperature[i] - 20, 0) * 0.002
    )

    # Higher humidity reduces moisture loss
    evaporation *= (1 - air_humidity[i] / 150)

    soil_moisture[i] = (
        soil_moisture[i - 1]
        - evaporation
        + np.random.normal(0, 0.15)
    )

    # Simulated irrigation events
    if soil_moisture[i] < 35:
        soil_moisture[i] += np.random.uniform(5, 9)

    # Keep moisture within realistic limits
    soil_moisture[i] = np.clip(
        soil_moisture[i], 20, 85
    )

# Create dataset
df = pd.DataFrame({
    "timestamp": timestamps,
    "soil_moisture": soil_moisture,
    "temperature": temperature,
    "air_humidity": air_humidity,
    "soil_temperature": soil_temperature
})

# Target: predict soil moisture at the next time step
df["soil_moisture_next"] = df["soil_moisture"].shift(-1)

# Remove final row (no next-step target available)
df.dropna(inplace=True)

# Save dataset
os.makedirs("data", exist_ok=True)

output_path = "data/historical_sensor_data.csv"
df.to_csv(output_path, index=False)

print("\nHistorical dataset created successfully!")
print("----------------------------------------")
print("Total records:", len(df))
print("Time interval: 10 minutes")
print("Duration: 14 days")
print("Saved to:", output_path)

print("\nDataset preview:")
print(df.head())

print("\nDataset information:")
print(df.describe())
