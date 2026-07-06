import streamlit as st
import joblib
import numpy as np

# ==========================
# Load Model & Scaler
# ==========================

model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# ==========================
# Page Settings
# ==========================

st.set_page_config(
    page_title="Clinical Disease Diagnostics Engine",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Clinical Disease Diagnostics Engine")
st.write("Enter Patient Information")

st.markdown("---")

# ==========================
# Patient Inputs
# ==========================

age = st.slider("Age", 20, 80, 40)

sex = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

sex = 1 if sex == "Male" else 0

cp = st.slider("Chest Pain Type", 0, 3, 1)

trestbps = st.slider("Resting Blood Pressure", 90, 200, 120)

chol = st.slider("Cholesterol", 100, 600, 200)

fbs = st.selectbox(
    "Fasting Blood Sugar",
    [0, 1]
)

restecg = st.slider("Rest ECG", 0, 2, 1)

thalach = st.slider("Maximum Heart Rate", 70, 220, 150)

exang = st.selectbox(
    "Exercise Induced Angina",
    [0, 1]
)

oldpeak = st.slider("Old Peak", 0.0, 6.5, 1.0)

slope = st.slider("Slope", 0, 2, 1)

ca = st.slider("Major Vessels", 0, 4, 0)

thal = st.slider("Thal", 0, 3, 2)

# ==========================
# Prediction
# ==========================

if st.button("Predict Disease"):

    patient_data = np.array([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]])

    # Scale Data
    patient_data = scaler.transform(patient_data)

    # Prediction
    prediction = model.predict(patient_data)

    # Probability
    probability = model.predict_proba(patient_data)

    st.markdown("---")

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    st.subheader("Prediction Probability")

    st.write(f"Healthy : {probability[0][0]*100:.2f}%")
    st.write(f"Disease : {probability[0][1]*100:.2f}%")

    st.progress(float(probability[0][1]))