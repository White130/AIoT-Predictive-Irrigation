
import os
import csv
import random
import tkinter as tk
from tkinter import ttk
from datetime import datetime
from collections import deque

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from models.predict import predict_next_moisture


# ---------------- CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_FILE = os.path.join(DATA_DIR, "sensor_readings.csv")

os.makedirs(DATA_DIR, exist_ok=True)

UPDATE_INTERVAL = 2000
SEQUENCE_LENGTH = 12
TARGET_MOISTURE = 45.0

sensor_data = {
    "soil_moisture": 45.0,
    "temperature": 26.0,
    "air_humidity": 60.0,
    "soil_temperature": 23.0
}

prediction_history = deque(maxlen=SEQUENCE_LENGTH)

time_history = deque(maxlen=30)
moisture_history = deque(maxlen=30)
temperature_history = deque(maxlen=30)
humidity_history = deque(maxlen=30)

predicted_moisture = None
irrigation_level = 0


# ---------------- CSV SETUP ----------------

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "timestamp",
            "soil_moisture",
            "temperature",
            "air_humidity",
            "soil_temperature",
            "predicted_moisture",
            "irrigation_level",
            "sensor_status"
        ])


# ---------------- SENSOR SIMULATION ----------------

def generate_sensor_data():
    global sensor_data

    sensor_data["temperature"] += random.uniform(-0.5, 0.5)
    sensor_data["air_humidity"] += random.uniform(-1.5, 1.5)
    sensor_data["soil_temperature"] += random.uniform(-0.3, 0.3)

    evaporation = max(0.05, sensor_data["temperature"] * 0.003)

    sensor_data["soil_moisture"] -= evaporation
    sensor_data["soil_moisture"] += random.uniform(-0.4, 0.4)

    # Simulate irrigation adding water to the soil
    if irrigation_level > 0:
        sensor_data["soil_moisture"] += irrigation_level * 0.025

    sensor_data["soil_moisture"] = max(
        15, min(85, sensor_data["soil_moisture"])
    )

    sensor_data["temperature"] = max(
        15, min(40, sensor_data["temperature"])
    )

    sensor_data["air_humidity"] = max(
        25, min(95, sensor_data["air_humidity"])
    )

    sensor_data["soil_temperature"] = max(
        12, min(38, sensor_data["soil_temperature"])
    )


def validate_sensor_data():
    for value in sensor_data.values():
        if not isinstance(value, (int, float)):
            return False
        if not 0 <= value <= 100:
            return False

    if not 10 <= sensor_data["temperature"] <= 45:
        return False

    if not 10 <= sensor_data["soil_temperature"] <= 45:
        return False

    return True


# ---------------- IRRIGATION CONTROLLER ----------------

def calculate_irrigation(prediction):
    """
    Proportional irrigation controller.
    The LSTM predicts moisture; this controller decides irrigation.
    """

    if prediction is None:
        return 0

    if not validate_sensor_data():
        return 0

    # Safety: do not irrigate when soil is already very wet
    if sensor_data["soil_moisture"] >= 70:
        return 0

    error = TARGET_MOISTURE - prediction

    if error <= 0:
        return 0

    # Proportional control
    level = error * 5

    return min(100, max(0, level))


# ---------------- SAVE DATA ----------------

def save_sensor_data():
    with open(CSV_FILE, "a", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            round(sensor_data["soil_moisture"], 2),
            round(sensor_data["temperature"], 2),
            round(sensor_data["air_humidity"], 2),
            round(sensor_data["soil_temperature"], 2),
            round(predicted_moisture, 2)
            if predicted_moisture is not None else "",
            round(irrigation_level, 2),
            "Normal" if validate_sensor_data() else "Error"
        ])


# ---------------- DASHBOARD WINDOW ----------------

root = tk.Tk()
root.title("AIoT Predictive Irrigation System")
root.geometry("1250x850")
root.configure(bg="#101820")

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "TLabel",
    background="#1c2b36",
    foreground="white",
    font=("Arial", 11)
)

style.configure(
    "TButton",
    font=("Arial", 11, "bold")
)

header = tk.Label(
    root,
    text="AIoT-Based Predictive Irrigation System",
    font=("Arial", 22, "bold"),
    bg="#101820",
    fg="#00d4aa"
)
header.pack(pady=15)

subtitle = tk.Label(
    root,
    text="Smart Tomato Farming | Live Monitoring and LSTM Prediction",
    font=("Arial", 11),
    bg="#101820",
    fg="white"
)
subtitle.pack(pady=3)


# ---------------- SENSOR CARDS ----------------

cards_frame = tk.Frame(root, bg="#101820")
cards_frame.pack(fill="x", padx=15, pady=15)

def create_card(parent, title, initial_value):
    card = tk.Frame(
        parent,
        bg="#1c2b36",
        padx=15,
        pady=15,
        highlightbackground="#304452",
        highlightthickness=1
    )

    card.pack(side="left", expand=True, fill="both", padx=6)

    tk.Label(
        card,
        text=title,
        bg="#1c2b36",
        fg="#b8c7d1",
        font=("Arial", 11)
    ).pack()

    value_label = tk.Label(
        card,
        text=initial_value,
        bg="#1c2b36",
        fg="#00d4aa",
        font=("Arial", 20, "bold")
    )
    value_label.pack(pady=8)

    return value_label


moisture_label = create_card(
    cards_frame, "Soil Moisture", "45 %"
)

temperature_label = create_card(
    cards_frame, "Air Temperature", "26 °C"
)

humidity_label = create_card(
    cards_frame, "Air Humidity", "60 %"
)

soil_temperature_label = create_card(
    cards_frame, "Soil Temperature", "23 °C"
)


# ---------------- MAIN CONTENT ----------------

content_frame = tk.Frame(root, bg="#101820")
content_frame.pack(fill="both", expand=True, padx=15, pady=5)

chart_frame = tk.Frame(content_frame, bg="#1c2b36")
chart_frame.pack(side="left", fill="both", expand=True, padx=5)

control_frame = tk.Frame(
    content_frame,
    bg="#1c2b36",
    width=300
)
control_frame.pack(side="right", fill="y", padx=5)
control_frame.pack_propagate(False)


# ---------------- LSTM PREDICTION PANEL ----------------

tk.Label(
    control_frame,
    text="LSTM PREDICTION",
    font=("Arial", 15, "bold"),
    bg="#1c2b36",
    fg="#00d4aa"
).pack(pady=(25, 15))

prediction_label = tk.Label(
    control_frame,
    text="Waiting for data...",
    font=("Arial", 20, "bold"),
    bg="#1c2b36",
    fg="white"
)
prediction_label.pack(pady=10)

prediction_status_label = tk.Label(
    control_frame,
    text="Collecting sensor readings: 0/12",
    font=("Arial", 10),
    bg="#1c2b36",
    fg="#b8c7d1"
)
prediction_status_label.pack(pady=5)


tk.Label(
    control_frame,
    text="IRRIGATION CONTROL",
    font=("Arial", 15, "bold"),
    bg="#1c2b36",
    fg="#00d4aa"
).pack(pady=(40, 15))

pump_label = tk.Label(
    control_frame,
    text="PUMP: STANDBY",
    font=("Arial", 17, "bold"),
    bg="#1c2b36",
    fg="#f1c40f"
)
pump_label.pack(pady=10)

irrigation_label = tk.Label(
    control_frame,
    text="Irrigation Level: 0%",
    font=("Arial", 12),
    bg="#1c2b36",
    fg="white"
)
irrigation_label.pack(pady=8)

sensor_status_label = tk.Label(
    control_frame,
    text="Sensor Status: Normal",
    font=("Arial", 11),
    bg="#1c2b36",
    fg="#2ecc71"
)
sensor_status_label.pack(pady=20)


# ---------------- CHARTS ----------------

figure, axes = plt.subplots(3, 1, figsize=(8, 7))
figure.patch.set_facecolor("#1c2b36")
figure.tight_layout(pad=3)

canvas = FigureCanvasTkAgg(figure, master=chart_frame)
canvas.get_tk_widget().pack(fill="both", expand=True, padx=5, pady=5)


def update_charts():
    labels = list(time_history)

    for axis in axes:
        axis.clear()
        axis.set_facecolor("#263746")
        axis.tick_params(colors="white")
        axis.grid(True, alpha=0.2)

        for spine in axis.spines.values():
            spine.set_color("#536777")

    axes[0].plot(
        labels,
        list(moisture_history),
        color="#00d4aa",
        label="Actual Moisture"
    )

    if predicted_moisture is not None and labels:
        axes[0].axhline(
            predicted_moisture,
            color="#f1c40f",
            linestyle="--",
            label="Latest LSTM Prediction"
        )

    axes[0].set_title(
        "Soil Moisture",
        color="white"
    )
    axes[0].set_ylabel("%", color="white")
    axes[0].legend(facecolor="#263746", labelcolor="white")

    axes[1].plot(
        labels,
        list(temperature_history),
        color="#ff9966"
    )
    axes[1].set_title(
        "Air Temperature",
        color="white"
    )
    axes[1].set_ylabel("°C", color="white")

    axes[2].plot(
        labels,
        list(humidity_history),
        color="#66b3ff"
    )
    axes[2].set_title(
        "Air Humidity",
        color="white"
    )
    axes[2].set_ylabel("%", color="white")

    for axis in axes:
        axis.set_xlabel("Recent readings", color="white")

    figure.tight_layout(pad=2)
    canvas.draw_idle()


# ---------------- MAIN UPDATE FUNCTION ----------------

def update_dashboard():
    global predicted_moisture, irrigation_level

    generate_sensor_data()

    current_time = datetime.now().strftime("%H:%M:%S")

    time_history.append(current_time)
    moisture_history.append(sensor_data["soil_moisture"])
    temperature_history.append(sensor_data["temperature"])
    humidity_history.append(sensor_data["air_humidity"])

    prediction_history.append(sensor_data.copy())

    moisture_label.config(
        text=f"{sensor_data['soil_moisture']:.1f} %"
    )

    temperature_label.config(
        text=f"{sensor_data['temperature']:.1f} °C"
    )

    humidity_label.config(
        text=f"{sensor_data['air_humidity']:.1f} %"
    )

    soil_temperature_label.config(
        text=f"{sensor_data['soil_temperature']:.1f} °C"
    )

    if validate_sensor_data():
        sensor_status_label.config(
            text="Sensor Status: Normal",
            fg="#2ecc71"
        )
    else:
        sensor_status_label.config(
            text="Sensor Status: Error",
            fg="#e74c3c"
        )

    # Wait until 12 readings are available
    if len(prediction_history) < SEQUENCE_LENGTH:
        predicted_moisture = None
        irrigation_level = 0

        prediction_label.config(text="Waiting...")
        prediction_status_label.config(
            text=f"Collecting sensor readings: "
                 f"{len(prediction_history)}/12"
        )

    else:
        try:
            recent_data = pd.DataFrame(
                list(prediction_history)
            )

            predicted_moisture = predict_next_moisture(
                recent_data
            )

            prediction_label.config(
                text=f"{predicted_moisture:.2f} %"
            )

            prediction_status_label.config(
                text="Next soil moisture prediction"
            )

            irrigation_level = calculate_irrigation(
                predicted_moisture
            )

        except Exception as error:
            predicted_moisture = None
            irrigation_level = 0

            prediction_label.config(text="Unavailable")
            prediction_status_label.config(
                text=f"Prediction error: {error}"
            )

    if irrigation_level > 0:
        pump_label.config(
            text="PUMP: ON (SIMULATED)",
            fg="#2ecc71"
        )
    else:
        pump_label.config(
            text="PUMP: OFF",
            fg="#f1c40f"
        )

    irrigation_label.config(
        text=f"Irrigation Level: {irrigation_level:.1f}%"
    )

    save_sensor_data()
    update_charts()

    root.after(UPDATE_INTERVAL, update_dashboard)


# ---------------- START APPLICATION ----------------

update_dashboard()
root.mainloop()
