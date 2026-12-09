from datetime import date
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Australian Weather Forecasting",
    page_icon="🌦️",
    layout="wide",
)

MODELS_DIR = Path(__file__).resolve().parent / "models"


@st.cache_resource
def load_artifacts():
  with open(MODELS_DIR / "log_reg_rain_model.pkl", "rb") as f:
    log_reg = pickle.load(f)
  with open(MODELS_DIR / "rf_rain_model.pkl", "rb") as f:
    rf_model = pickle.load(f)
  with open(MODELS_DIR / "xgb_rain_model.pkl", "rb") as f:
    xgb_clf = pickle.load(f)
  with open(MODELS_DIR / "lr_maxtemp_model.pkl", "rb") as f:
    lr_model = pickle.load(f)
  with open(MODELS_DIR / "xgb_maxtemp_model.pkl", "rb") as f:
    xgb_reg = pickle.load(f)
  with open(MODELS_DIR / "label_encoders.pkl", "rb") as f:
    encoders = pickle.load(f)
  with open(MODELS_DIR / "feature_columns.pkl", "rb") as f:
    feature_cols = pickle.load(f)

  return {
      "log_reg": log_reg,
      "rf_model": rf_model,
      "xgb_clf": xgb_clf,
      "lr_model": lr_model,
      "xgb_reg": xgb_reg,
      "encoders": encoders,
      "feature_cols": feature_cols,
  }


try:
  artifacts = load_artifacts()
except FileNotFoundError as e:
  st.error(
      f"Missing model file: {e}. Make sure you ran Step 10 of your notebook"
      " and saved all .pkl files inside the `models/` folder."
  )
  st.stop()

encoders = artifacts["encoders"]
feature_cols = artifacts["feature_cols"]
locations = sorted(list(encoders["Location"].classes_))

# --- Header ---
st.title("🌦️ Next-Day Weather Forecasting System")
st.markdown(
    "Predict **Tomorrow's Rainfall (`RainTomorrow`)** and **Tomorrow's"
    " Maximum Temperature (`MaxTemp_Tomorrow`)** using models trained on the"
    " Australian Weather dataset."
)

# --- Sidebar: Model Selection ---
st.sidebar.header("⚙️ Model Configuration")
rain_model_choice = st.sidebar.selectbox(
    "Rain Classification Model",
    ["XGBoost Classifier", "Random Forest", "Logistic Regression"],
)
temp_model_choice = st.sidebar.selectbox(
    "Max Temperature Regression Model",
    ["XGBoost Regressor", "Linear Regression"],
)

# --- Main Input Form ---
with st.form("weather_input_form"):
  st.subheader("1. Location & Date")
  col1, col2, col3 = st.columns(3)
  with col1:
    location = st.selectbox(
        "Location",
        locations,
        index=locations.index("Sydney") if "Sydney" in locations else 0,
    )
  with col2:
    selected_date = st.date_input("Observation Date", value=date(2024, 6, 15))
  with col3:
    rain_today = st.selectbox("Did it rain today? (RainToday)", ["No", "Yes"])

  st.subheader("2. Temperature & Rainfall")
  col1, col2, col3, col4, col5 = st.columns(5)
  with col1:
    min_temp = st.number_input("MinTemp (°C)", value=13.5, step=0.5)
  with col2:
    max_temp = st.number_input("MaxTemp (°C)", value=23.0, step=0.5)
  with col3:
    temp_9am = st.number_input("Temp9am (°C)", value=17.5, step=0.5)
  with col4:
    temp_3pm = st.number_input("Temp3pm (°C)", value=21.5, step=0.5)
  with col5:
    rainfall = st.number_input(
        "Rainfall (mm)", min_value=0.0, value=0.0, step=0.5
    )

  st.subheader("3. Wind, Humidity & Atmospheric Pressure")
  col1, col2, col3 = st.columns(3)
  with col1:
    wind_gust_speed = st.number_input(
        "WindGustSpeed (km/h)", min_value=0.0, value=39.0, step=1.0
    )
    wind_speed_9am = st.number_input(
        "WindSpeed9am (km/h)", min_value=0.0, value=13.0, step=1.0
    )
    wind_speed_3pm = st.number_input(
        "WindSpeed3pm (km/h)", min_value=0.0, value=19.0, step=1.0
    )
  with col2:
    humidity_9am = st.slider("Humidity9am (%)", 0, 100, 68)
    humidity_3pm = st.slider("Humidity3pm (%)", 0, 100, 52)
  with col3:
    pressure_9am = st.number_input(
        "Pressure9am (hPa)", value=1017.5, step=0.5
    )
    pressure_3pm = st.number_input(
        "Pressure3pm (hPa)", value=1015.0, step=0.5
    )

  submitted = st.form_submit_button(
      "🔮 Predict Tomorrow's Weather", use_container_width=True
  )

# --- Prediction Logic ---
if submitted:
  # Encode categorical inputs with the saved LabelEncoders
  encoded_location = encoders["Location"].transform([location])[0]
  encoded_rain_today = encoders["RainToday"].transform([rain_today])[0]

  raw_input = {
      "Location": encoded_location,
      "MinTemp": min_temp,
      "MaxTemp": max_temp,
      "Rainfall": rainfall,
      "WindGustSpeed": wind_gust_speed,
      "WindSpeed9am": wind_speed_9am,
      "WindSpeed3pm": wind_speed_3pm,
      "Humidity9am": humidity_9am,
      "Humidity3pm": humidity_3pm,
      "Pressure9am": pressure_9am,
      "Pressure3pm": pressure_3pm,
      "Temp9am": temp_9am,
      "Temp3pm": temp_3pm,
      "RainToday": encoded_rain_today,
      "month": selected_date.month,
      "day": selected_date.day,
  }

  # Arrange columns in the exact order used during model training
  input_df = pd.DataFrame([raw_input])[feature_cols]

  # Select classification model
  clf_map = {
      "XGBoost Classifier": artifacts["xgb_clf"],
      "Random Forest": artifacts["rf_model"],
      "Logistic Regression": artifacts["log_reg"],
  }
  clf_model = clf_map[rain_model_choice]
  rain_pred = clf_model.predict(input_df)[0]
  rain_prob = clf_model.predict_proba(input_df)[0][1]

  # Select regression model
  reg_map = {
      "XGBoost Regressor": artifacts["xgb_reg"],
      "Linear Regression": artifacts["lr_model"],
  }
  reg_model = reg_map[temp_model_choice]
  temp_pred = reg_model.predict(input_df)[0]

  # --- Display Results ---
  st.divider()
  st.subheader("📊 Forecast Results")
  res_col1, res_col2 = st.columns(2)

  with res_col1:
    st.markdown(f"**Rain Forecast ({rain_model_choice})**")
    if rain_pred == 1:
      st.error(f"🌧️ **Rain Expected Tomorrow** (Probability: {rain_prob:.1%})")
    else:
      st.success(
          f"☀️ **No Rain Expected Tomorrow** (Rain Probability:"
          f" {rain_prob:.1%})"
      )
    st.progress(float(rain_prob))

  with res_col2:
    st.markdown(f"**Temperature Forecast ({temp_model_choice})**")
    delta_temp = temp_pred - max_temp
    st.metric(
        label="Predicted Max Temperature Tomorrow",
        value=f"{temp_pred:.1f} °C",
        delta=f"{delta_temp:+.1f} °C vs today",
    )
