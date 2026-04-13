import os
import streamlit as st
import pandas as pd
import pickle

# -------------------------------
# Page Config (must be first)
# -------------------------------
st.set_page_config(page_title="Paddy Variety Prediction", layout="centered")

# -------------------------------
# Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "paddydataset.pkl")

# -------------------------------
# Load Model Package
# -------------------------------
@st.cache_resource
def load_model_package(path):
    if not os.path.exists(path):
        st.error(f"Model file not found at: {path}")
        st.stop()
    with open(path, "rb") as f:
        return pickle.load(f)

model_package = load_model_package(MODEL_PATH)

# -------------------------------
# Model Selection
# -------------------------------

with open(MODEL_PATH, "rb") as f:
    model_package = pickle.load(f)

model = model_package["model"]
preprocessor = model_package["preprocessor"]
svd = model_package["svd"]
accuracy = model_package["accuracy"]

# Sidebar metric
st.sidebar.metric("Model Accuracy", f"{accuracy:.2f}")

# -------------------------------
# UI
# -------------------------------
st.title("🌾 Paddy Variety Prediction")
st.markdown("---")
st.subheader("Provide field details to predict Paddy Variety")

# -------------------------------
# Input Form
# -------------------------------
with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        hectares = st.number_input("Hectares", 0.0)
        agriblock = st.number_input("Agriblock", 0.0)
        soil_types = st.number_input("Soil Types", 0.0)
        seedrate = st.number_input("Seedrate (Kg)", 0.0)
        nursery = st.number_input("Nursery", 0.0)
        nursery_area = st.number_input("Nursery area (Cents)", 0.0)

    with col2:
        dap = st.number_input("DAP 20 days", 0.0)
        urea = st.number_input("Urea 40 Days", 0.0)
        potash = st.number_input("Potash 50 Days", 0.0)
        micronutrients = st.number_input("Micronutrients 70 Days", 0.0)
        pest = st.number_input("Pest 60 Day (ml)", 0.0)
        rain = st.number_input("30 Day Rain (mm)", 0.0)

    submit = st.form_submit_button("Predict Variety")

# -------------------------------
# Prediction
# -------------------------------
if submit:

    input_data = pd.DataFrame([{
        "Hectares": hectares,
        "Agriblock": agriblock,
        "Soil Types": soil_types,
        "Seedrate(in Kg)": seedrate,
        "Nursery": nursery,
        "Nursery area (Cents)": nursery_area,
        "DAP_20days": dap,
        "Urea_40Days": urea,
        "Potash_50Days": potash,
        "Micronutrients_70Days": micronutrients,
        "Pest_60Day(in ml)": pest,
        "30DRain( in mm)": rain
    }])

    # Align columns
    input_data = input_data.reindex(columns=preprocessor.feature_names_in_, fill_value=0)

    reverse_mapping = {
    0: "CO_43",
    1: "Delux Ponni",
    2: "Ponmani"
}

    try:
        processed_data = preprocessor.transform(input_data)
        processed_data = svd.transform(processed_data)

        prediction = model.predict(processed_data)[0]
        prediction_label = reverse_mapping[prediction]

        st.success(f"🌾 Predicted Paddy Variety: **{prediction_label}**")

    except Exception as e:
        st.error(f"Prediction Error: {str(e)}")