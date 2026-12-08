
import os
import numpy as np
import pandas as pd


from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, LSTM, Dense

# File locations
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATA_FILE = os.path.join(
    BASE_DIR, "data", "historical_sensor_data.csv"
)

MODEL_FILE = os.path.join(
    os.path.dirname(__file__), "lstm_model.keras"
)

SEQUENCE_LENGTH = 12

_model = None
_min_value = None
_max_value = None


def train_or_load_model():

    global _model, _min_value, _max_value

    if _model is not None:
        return _model

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            "Historical dataset not found. Run data_generation.py first."
        )

    df = pd.read_csv(DATA_FILE)

    moisture = df["soil_moisture"].values.astype(float)

    _min_value = float(np.min(moisture))
    _max_value = float(np.max(moisture))

    scaled = (
        (moisture - _min_value)
        / (_max_value - _min_value + 1e-8)
    )

    X, y = [], []

    for i in range(SEQUENCE_LENGTH, len(scaled)):

        X.append(scaled[i-SEQUENCE_LENGTH:i])
        y.append(scaled[i])

    X = np.array(X).reshape(-1, SEQUENCE_LENGTH, 1)
    y = np.array(y)

    if os.path.exists(MODEL_FILE):

        _model = load_model(MODEL_FILE)

        print("Existing LSTM model loaded!")

    else:

        _model = Sequential([
            Input(shape=(SEQUENCE_LENGTH, 1)),
            LSTM(16),
            Dense(1)
        ])

        _model.compile(
            optimizer="adam",
            loss="mean_squared_error"
        )

        print("Training LSTM model...")

        _model.fit(
            X,
            y,
            epochs=5,
            batch_size=32,
            verbose=0
        )

        _model.save(MODEL_FILE)

        print("LSTM model trained and saved!")

    return _model


def predict_next_moisture(recent_data):

    model = train_or_load_model()

    if "soil_moisture" not in recent_data.columns:
        raise ValueError("Missing soil_moisture column")

    values = recent_data["soil_moisture"].values.astype(float)

    if len(values) < SEQUENCE_LENGTH:
        raise ValueError("At least 12 readings are required")

    values = values[-SEQUENCE_LENGTH:]

    scaled = (
        (values - _min_value)
        / (_max_value - _min_value + 1e-8)
    )

    X = scaled.reshape(1, SEQUENCE_LENGTH, 1)

    prediction = model.predict(X, verbose=0)[0][0]

    prediction = (
        prediction * (_max_value - _min_value)
        + _min_value
    )

    return float(np.clip(prediction, 0, 100))
