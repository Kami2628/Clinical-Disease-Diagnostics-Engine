import streamlit as st
import joblib
import numpy as np
import pandas as pd
from datetime import datetime


st.set_page_config(
    page_title="Clinical Disease Diagnostics Engine",
    page_icon="🏥",
    layout="wide"
)


# Load Model

model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")


# Sidebar

st.sidebar.title("🏥 Clinical Disease Diagnostics")

st.sidebar.success("Model Loaded Successfully")


st.sidebar.markdown("---")
st.sidebar.write("Developed By")
st.sidebar.write("Kami Khan")


# Main

st.title("🏥 Clinical Disease Diagnostics Engine")

st.write(
    "AI Based Heart Disease Prediction System"
)

st.markdown("---")


col1, col2, col3 = st.columns(3)


with col1:
    st.metric("Model", "XGBoost")


with col2:
    st.metric("Prediction Type", "Binary")


with col3:
    st.metric(
        "Date",
        datetime.now().strftime("%d-%m-%Y")
    )


st.markdown("---")


st.header("Patient Information")


left_col, right_col = st.columns(2)


with left_col:

    age = st.slider(
        "🎂 Age",
        20,
        80,
        40
    )


    gender = st.selectbox(
        "👤 Gender",
        ["Male","Female"]
    )

    sex = 1 if gender=="Male" else 0


    cp = st.selectbox(
        "❤️ Chest Pain Type",
        [0,1,2,3]
    )


    trestbps = st.slider(
        "🩸 Blood Pressure",
        90,
        200,
        120
    )


    chol = st.slider(
        "🧪 Cholesterol",
        100,
        600,
        200
    )


    fbs = st.selectbox(
        "🍬 Fasting Blood Sugar",
        [0,1]
    )


    restecg = st.selectbox(
        "📈 Rest ECG",
        [0,1,2]
    )



with right_col:


    thalach = st.slider(
        "💓 Maximum Heart Rate",
        70,
        220,
        150
    )


    exang = st.selectbox(
        "🏃 Exercise Induced Angina",
        [0,1]
    )


    oldpeak = st.slider(
        "📉 Old Peak",
        0.0,
        6.5,
        1.0
    )


    slope = st.selectbox(
        "📊 Slope",
        [0,1,2]
    )


    ca = st.selectbox(
        "🩺 Major Vessels",
        [0,1,2,3,4]
    )


    thal = st.selectbox(
        "🧬 Thal",
        [0,1,2,3]
    )



st.markdown("---")


predict = st.button(
    "🔍 Predict Heart Disease",
    use_container_width=True
)



if predict:


    patient = np.array([[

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


    patient = scaler.transform(patient)


    prediction = model.predict(patient)


    probability = model.predict_proba(patient)



    st.subheader("Prediction Result")


    if prediction[0] == 1:

        st.error(
            "⚠️ High Risk of Heart Disease"
        )

    else:

        st.success(
            "✅ Low Risk of Heart Disease"
        )


    st.metric(
        "Disease Probability",
        f"{probability[0][1]*100:.2f}%"
    )


    st.progress(
        float(probability[0][1])
    )



    st.subheader("Risk Level")


    risk = probability[0][1]*100


    if risk < 30:
        st.success("🟢 Low Risk")

    elif risk < 70:
        st.warning("🟡 Medium Risk")

    else:
        st.error("🔴 High Risk")



    st.subheader("Patient Summary")


    summary = pd.DataFrame({

        "Feature":[
            "Age",
            "Gender",
            "Chest Pain",
            "Blood Pressure",
            "Cholesterol",
            "Max Heart Rate"
        ],


        "Value":[
            age,
            gender,
            cp,
            trestbps,
            chol,
            thalach
        ]

    })


    st.dataframe(
        summary,
        use_container_width=True
    )



    st.subheader("Prediction Probability")


    chart = pd.DataFrame({

        "Probability":[

            probability[0][0]*100,
            probability[0][1]*100

        ]

    },
    index=[
        "Healthy",
        "Disease"
    ])


    st.bar_chart(chart)

    st.caption(
"Clinical Disease Diagnostics Engine | Machine Learning Project | Developed by Kami Khan"
)