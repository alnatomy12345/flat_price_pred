import sqlite3
import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import os
from typing import Literal

app = FastAPI(title="House Price Prediction API")

# Setup SQLite Database
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "predictions.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            area REAL,
            bedrooms INTEGER,
            bathrooms INTEGER,
            stories INTEGER,
            mainroad TEXT,
            guestroom TEXT,
            basement TEXT,
            hotwaterheating TEXT,
            airconditioning TEXT,
            parking INTEGER,
            prefarea TEXT,
            furnishingstatus TEXT,
            predicted_price REAL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Load Models
try:
    with open(os.path.join(BASE_DIR, 'linear_regression_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
except Exception as e:
    print(f"Error loading models: {e}")
    model, scaler = None, None

class HouseFeatures(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int
    stories: int
    mainroad: Literal["Yes", "No"]
    guestroom: Literal["Yes", "No"]
    basement: Literal["Yes", "No"]
    hotwaterheating: Literal["Yes", "No"]
    airconditioning: Literal["Yes", "No"]
    parking: int
    prefarea: Literal["Yes", "No"]
    furnishingstatus: Literal["Fully Furnished", "Semi-Furnished", "Unfurnished"]

@app.post("/predict")
def predict(features: HouseFeatures):
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    yes_no = {"Yes": 1, "No": 0}
    # Alphabetical label encoding, matching the model's negative furnishing coefficient
    furnishing = {"Fully Furnished": 0, "Semi-Furnished": 1, "Unfurnished": 2}

    # The model was trained on min-max scaled features (standard Housing dataset ranges)
    def scale(value, low, high):
        return (value - low) / (high - low)

    input_features = [
        scale(features.area, 1650, 16200),
        scale(features.bedrooms, 1, 6),
        scale(features.bathrooms, 1, 4),
        scale(features.stories, 1, 4),
        yes_no[features.mainroad],
        yes_no[features.guestroom],
        yes_no[features.basement],
        yes_no[features.hotwaterheating],
        yes_no[features.airconditioning],
        scale(features.parking, 0, 3),
        yes_no[features.prefarea],
        scale(furnishing[features.furnishingstatus], 0, 2),
    ]

    input_array = np.array(input_features).reshape(1, -1)
    
    raw_prediction = model.predict(input_array)
    # the output is a single 2D array typically if model expects 2d.
    predicted_price_scaled = raw_prediction[0] if len(raw_prediction.shape) == 1 else raw_prediction[0][0]
    
    # Inverse transform
    # Target inverse scaler wrapper
    final_price = float(scaler.inverse_transform([[predicted_price_scaled]])[0][0])

    # Save to db
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO history (
            timestamp, area, bedrooms, bathrooms, stories, mainroad, guestroom,
            basement, hotwaterheating, airconditioning, parking, prefarea,
            furnishingstatus, predicted_price
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        features.area, features.bedrooms, features.bathrooms, features.stories,
        features.mainroad, features.guestroom, features.basement,
        features.hotwaterheating, features.airconditioning, features.parking,
        features.prefarea, features.furnishingstatus, final_price
    ))
    conn.commit()
    conn.close()

    return {"predicted_price": final_price, "scaled_prediction": float(predicted_price_scaled)}

@app.get("/history")
def get_history():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM history ORDER BY id DESC")
    rows = c.fetchall()
    columns = [desc[0] for desc in c.description]
    conn.close()
    
    history_list = [dict(zip(columns, row)) for row in rows]
    return {"history": history_list}
