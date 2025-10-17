# ==========================================================
# 🌾 Mango Profit Prediction Backend (Date Validation v2.1)
# ==========================================================
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import xgboost as xgb
import openmeteo_requests
import requests_cache
from retry_requests import retry
from datetime import datetime, timedelta
import os

# ----------------------------------------------------------
# 1️ Setup Flask
# ----------------------------------------------------------
app = Flask(__name__)
CORS(app)

# ----------------------------------------------------------
# 2️ Load Trained Model
# ----------------------------------------------------------
model = xgb.XGBRegressor()
model.load_model("xgb_model_v1.json")  # Must match your trained model file name

# ----------------------------------------------------------
# 3️ Fetch Weather Data
# ----------------------------------------------------------
def fetch_weather_data(induction_date, harvest_date, latitude=15.3491, longitude=119.9668):
    """Fetch daily weather data between induction and harvest dates."""
    induction_dt = datetime.strptime(induction_date, "%Y-%m-%d")
    harvest_dt = datetime.strptime(harvest_date, "%Y-%m-%d")

    # Ensure harvest is after induction
    if harvest_dt <= induction_dt:
        harvest_dt = induction_dt + timedelta(days=120)

    print(f"🌦 Fetching weather data from {induction_dt.date()} to {harvest_dt.date()}")

    cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": induction_dt.strftime("%Y-%m-%d"),
        "end_date": harvest_dt.strftime("%Y-%m-%d"),
        "daily": ["temperature_2m_max", "temperature_2m_min", "rain_sum"],
    }

    responses = openmeteo.weather_api(url, params=params)
    if not responses:
        print("⚠️ No weather data returned.")
        return pd.DataFrame()

    response = responses[0]
    daily = response.Daily()

    if daily is None:
        print("⚠️ Daily weather data is empty.")
        return pd.DataFrame()

    try:
        start_time = pd.to_datetime(daily.Time(), unit="s", utc=True)
        end_time = pd.to_datetime(daily.TimeEnd(), unit="s", utc=True)
        interval = pd.Timedelta(seconds=daily.Interval())

        data = {
            "date": pd.date_range(start=start_time, end=end_time - interval, freq=interval),
            "max_temp": daily.Variables(0).ValuesAsNumpy(),
            "min_temp": daily.Variables(1).ValuesAsNumpy(),
            "rainfall(mm)": daily.Variables(2).ValuesAsNumpy(),
        }

        df = pd.DataFrame(data)
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        return df
    except Exception as e:
        print("❌ Weather data parsing error:", str(e))
        return pd.DataFrame()


def aggregate_weather(weather_df):
    """Compute weather summary metrics."""
    if weather_df.empty:
        return [np.nan] * 5

    avg_temp = (weather_df["min_temp"] + weather_df["max_temp"]) / 2

    return [
        float(avg_temp.mean()),                   # avg_temp
        float(weather_df["rainfall(mm)"].mean()), # avg_rainfall
        float(weather_df["rainfall(mm)"].sum()),  # total_rainfall
        float(weather_df["min_temp"].min()),      # min_temp_stage
        float(weather_df["max_temp"].max())       # max_temp_stage
    ]

# ----------------------------------------------------------
# 4️ Feature Columns
# ----------------------------------------------------------
BASE_FEATURES = [
    "induced_trees", "spraying_frequency", "labor_worker", "working_days",
    "revenue", "growing_days", "total_yield",
    "avg_temp", "avg_rainfall", "total_rainfall",
    "fertilizer_No", "fertilizer_Yes",
    "process_Chemical_Induction", "process_Natural", "process_Palusot"
]

# ----------------------------------------------------------
# 5️ Routes
# ----------------------------------------------------------
@app.route("/")
def home():
    return "✅ Mango Profit Prediction Flask Backend is running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        print("📩 Received data:", data)

        if not data:
            return jsonify({"error": "No input data received"}), 400

        # Extract input fields
        induction_start = data.get("inductionStart", "2024-01-01")
        harvest_date = data.get("harvestDate", "2024-05-01")
        trees_induced = float(data.get("treesInduced", 0))
        spraying_frequency = float(data.get("sprayingFrequency", 0))
        labor_worker = float(data.get("workers", 0))
        working_days = float(data.get("workingDays", 0))
        revenue = float(data.get("revenue", 0))
        total_yield = float(data.get("totalYield", 0))
        fertilizer_usage = str(data.get("fertilizerUsage", "No"))
        production_process = str(data.get("productionProcess", "Chemical_Induction"))

        # Validate dates
        current_date = datetime.now().date()
        induction_dt = datetime.strptime(induction_start, "%Y-%m-%d").date()
        harvest_dt = datetime.strptime(harvest_date, "%Y-%m-%d").date()

        if induction_dt > current_date or harvest_dt > current_date:
            return jsonify({
                "error": "Invalid dates: Induction and harvest dates cannot exceed today's date.",
                "current_date": current_date.strftime("%Y-%m-%d")
            }), 400

        if harvest_dt <= induction_dt:
            return jsonify({
                "error": "Invalid date range: Harvest date must be after induction date."
            }), 400

        # Compute growing days
        growing_days = min(max((harvest_dt - induction_dt).days, 0), 150)

        # One-hot encode fertilizer
        fertilizer_encoded = [1.0 if fertilizer_usage == "No" else 0.0,
                              1.0 if fertilizer_usage == "Yes" else 0.0]

        # One-hot encode process
        process_encoded = [
            1.0 if production_process == "Chemical_Induction" else 0.0,
            1.0 if production_process == "Natural" else 0.0,
            1.0 if production_process == "Palusot" else 0.0
        ]

        # Fetch weather
        weather_df = fetch_weather_data(induction_start, harvest_date)
        avg_temp, avg_rainfall, total_rainfall, _, _ = aggregate_weather(weather_df)

        # Construct features
        features = [
            trees_induced, spraying_frequency, labor_worker, working_days,
            revenue, growing_days, total_yield,
            avg_temp, avg_rainfall, total_rainfall,
            *fertilizer_encoded, *process_encoded
        ]

        X_input = pd.DataFrame([features], columns=BASE_FEATURES).astype(np.float32)

        print("\n🧮 Feature Vector:")
        print(X_input.to_dict(orient="records")[0])

        # Predict
        prediction = model.predict(X_input)
        net_profit = float(prediction[0])
        print(f"💰 Predicted Net Profit: ₱{net_profit:,.2f}")

        # Return JSON response
        return jsonify({
            "net_profit": net_profit,
            "features": X_input.to_dict(orient="records")[0],
            "weather": {
                "avg_temp": avg_temp,
                "avg_rainfall": avg_rainfall,
                "total_rainfall": total_rainfall,
                "period_start": str(weather_df["date"].min().date() if not weather_df.empty else None),
                "period_end": str(weather_df["date"].max().date() if not weather_df.empty else None)
            }
        })

    except Exception as e:
        print("❌ Error during prediction:", str(e))
        return jsonify({"error": str(e)}), 500


# ----------------------------------------------------------
# 6️ Run Server
# ----------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
