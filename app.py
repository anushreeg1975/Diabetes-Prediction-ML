import pandas as pd
import streamlit as st
import joblib


# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)


# ==========================================
# LOAD TRAINED FILES
# ==========================================

model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")
test_accuracy = joblib.load("model_accuracy.pkl")


# ==========================================
# TITLE
# ==========================================

st.title("🩺 Diabetes Prediction System")

st.write(
    "This application uses a Random Forest machine learning "
    "model to predict the diabetes outcome based on patient information."
)

st.divider()


# ==========================================
# MODEL ACCURACY
# ==========================================

st.info(
    f"Model Test Accuracy: {test_accuracy * 100:.2f}%"
)


# ==========================================
# PATIENT INFORMATION
# ==========================================

st.subheader("Patient Information")

col1, col2 = st.columns(2)


# ---------- LEFT COLUMN ----------

with col1:

    pregnancies = st.number_input(
        "Number of Pregnancies",
        min_value=0,
        max_value=20,
        value=1
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0.0,
        max_value=200.0,
        value=70.0
    )

    insulin = st.number_input(
        "Insulin Level",
        min_value=0.0,
        max_value=1000.0,
        value=100.0
    )

    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=3.0,
        value=0.5
    )


# ---------- RIGHT COLUMN ----------

with col2:

    glucose = st.number_input(
        "Glucose Level",
        min_value=0.0,
        max_value=250.0,
        value=120.0
    )

    skin_thickness = st.number_input(
        "Skin Thickness",
        min_value=0.0,
        max_value=100.0,
        value=20.0
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        max_value=70.0,
        value=30.0
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=30
    )


# ==========================================
# PREDICTION
# ==========================================

if st.button("🔮 Predict", use_container_width=True):

    input_data = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        ]],
        columns=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ]
    )


    # Scale the user input
    std_data = scaler.transform(input_data)


    # Make prediction
    prediction = model.predict(std_data)


    # Display result
    if prediction[0] == 0:

        st.success(
            "✅ The person is not diabetic"
        )

    else:

        st.error(
            "⚠️ The person is diabetic"
        )


# ==========================================
# DISCLAIMER
# ==========================================

st.divider()

st.caption(
    "⚠️ This application is for educational purposes only "
    "and should not be used as a medical diagnosis."
)