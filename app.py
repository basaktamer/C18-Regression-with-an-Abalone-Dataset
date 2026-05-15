import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page config
st.set_page_config(page_title="Abalone Age Predictor", page_icon="🐌")

# 1. Load the saved model
@st.cache_resource # This keeps the model in memory so it doesn't reload every time
def load_model():
    return joblib.load('abalone_model.joblib')

model = load_model()

st.title("🐌 Abalone Age Predictor")
st.markdown("""
Predict the number of **Rings** (age) of an abalone based on physical measurements.
*Note: Age is roughly Rings + 1.5 years.*
""")

# 2. Input Section
st.sidebar.header("Input Measurements")

sex = st.sidebar.selectbox("Sex", options=['Infant', 'Male', 'Female'])
length = st.sidebar.number_input("Length", value=0.5, step=0.01)
diameter = st.sidebar.number_input("Diameter", value=0.4, step=0.01)
height = st.sidebar.number_input("Height", value=0.1, step=0.01)
whole_weight = st.sidebar.number_input("Whole weight", value=1.0, step=0.01)
shucked_weight = st.sidebar.number_input("Whole weight.1 (Shucked)", value=0.4, step=0.01)
viscera_weight = st.sidebar.number_input("Whole weight.2 (Viscera)", value=0.2, step=0.01)
shell_weight = st.sidebar.number_input("Shell weight", value=0.3, step=0.01)

# 3. Logic for Prediction
if st.button("Predict Age"):
    # Encode Sex
    sex_map = {'Infant': 0, 'Male': 1, 'Female': 2}
    sex_encoded = sex_map[sex]
    
    # Calculate Water Weight (the engineered feature)
    water_weight = whole_weight - (shucked_weight + viscera_weight + shell_weight)
    if water_weight < 0:
        water_weight = 0
        
    # Create DataFrame (Order must match training!)
    input_df = pd.DataFrame([[
        sex_encoded, length, diameter, height, 
        whole_weight, shucked_weight, viscera_weight, 
        shell_weight, water_weight
    ]], columns=['Sex', 'Length', 'Diameter', 'Height', 'Whole weight', 
                 'Whole weight.1', 'Whole weight.2', 'Shell weight', 'Water weight'])
    
    # Prediction
    prediction_log = model.predict(input_df)
    prediction_actual = np.expm1(prediction_log)[0]
    
    # Display Result
    st.success(f"### Predicted Rings: {prediction_actual:.2f}")
    st.info(f"### Estimated Age: {prediction_actual + 1.5:.2f} years")

st.divider()
st.caption("Model trained for Kaggle Playground Series S4E4 | Validation RMSLE: 0.15303")