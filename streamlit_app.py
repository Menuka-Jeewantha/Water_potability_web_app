import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Set page configuration
st.set_page_config(page_title="Water Potability Prediction", layout="centered")

# Task 1.1: Load the model and scaler safely using st.cache_resource
@st.cache_resource
def load_assets():
    # Loading the Random Forest model and the scaler saved in the notebook
    model = joblib.load('water_potability_rf_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

try:
    rf_model, water_scaler = load_assets()
except Exception as e:
    st.error(f"Error loading model files: {e}. Please ensure 'water_potability_rf_model.pkl' and 'scaler.pkl' are in the same directory.")
    st.stop()

# Task 1.2: Display a clear title
st.title("🚰 Water Potability Prediction App")
st.markdown("""
This application predicts whether a water sample is **Potable** (safe for human consumption) or **Not Potable** based on its chemical and physical properties.
""")

# Task 1.3: Create user-friendly input widgets
st.header("Enter Water Metrics")

# Creating two columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    # Defaults are based on the training data means/medians mentioned in your notebook
    ph = st.number_input("pH Level (0-14)", min_value=0.0, max_value=14.0, value=7.03, step=0.1, help="The acidity or alkalinity of the water.")
    hardness = st.number_input("Hardness (mg/L)", min_value=0.0, value=196.36, help="Calcium and magnesium concentration.")
    solids = st.number_input("Total Dissolved Solids (ppm)", min_value=0.0, value=22014.05, help="Total dissolved mineral content.")
    chloramines = st.number_input("Chloramines (ppm)", min_value=0.0, value=7.12, help="Concentration of Chloramines in water.")
    sulfate = st.number_input("Sulfate (mg/L)", min_value=0.0, value=333.77, help="Concentration of Sulfates.")

with col2:
    conductivity = st.number_input("Conductivity (μS/cm)", min_value=0.0, value=426.20, help="Electrical conductivity of the water.")
    organic_carbon = st.number_input("Organic Carbon (ppm)", min_value=0.0, value=14.28, help="Total Organic Carbon content.")
    trihalomethanes = st.number_input("Trihalomethanes (μg/L)", min_value=0.0, value=66.39, help="Concentration of Trihalomethanes.")
    turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, value=3.96, help="Measure of light-emitting intensity of water.")

# Task 1.4 & 1.5: Prediction logic
if st.button("Predict Potability"):
    # Organize features into a DataFrame in the exact order used during training
    input_features = {
        'ph': ph,
        'Hardness': hardness,
        'Solids': solids,
        'Chloramines': chloramines,
        'Sulfate': sulfate,
        'Conductivity': conductivity,
        'Organic_carbon': organic_carbon,
        'Trihalomethanes': trihalomethanes,
        'Turbidity': turbidity
    }
    
    input_df = pd.DataFrame([input_features])
    
    # Pre-processing: Scale the inputs as done in training
    input_scaled = water_scaler.transform(input_df)
    
    # Make prediction and get probability
    prediction = rf_model.predict(input_scaled)[0]
    prediction_proba = rf_model.predict_proba(input_scaled)[0]
    
    # Task 1.6: Display final prediction
    st.divider()
    if prediction == 1:
        st.success("### Result: Potable")
        st.write(f"The model is **{prediction_proba[1]:.2%}** confident that this water is safe for consumption.")
    else:
        st.error("### Result: Not Potable")
        st.write(f"The model is **{prediction_proba[0]:.2%}** confident that this water is not safe for consumption.")

st.sidebar.info("Model: Random Forest Classifier\n\nFeatures based on 'Water Potability' dataset.")