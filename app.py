import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("SVM_linear.pkl")


# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Lung Cancer Prediction",
    page_icon="🫁",
    layout="centered"
)

st.title("🫁 Lung Cancer Prediction")
st.write("Please enter the client's information below.")


# -----------------------------
# Helper function
# -----------------------------
def yes_no_input(label):
    value = st.selectbox(
        label,
        ["No", "Yes"]
    )

    return 1 if value == "Yes" else 0


# -----------------------------
# User inputs
# -----------------------------

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

# Convert gender to 0/1
gender = 1 if gender == "Male" else 0


age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30,
    step=1
)

smoking = yes_no_input("Smoking")

yellow_fingers = yes_no_input("Yellow Fingers")

anxiety = yes_no_input("Anxiety")

peer_pressure = yes_no_input("Peer Pressure")

chronic_disease = yes_no_input("Chronic Disease")

fatigue = yes_no_input("Fatigue")

allergy = yes_no_input("Allergy")

wheezing = yes_no_input("Wheezing")

alcohol = yes_no_input("Alcohol Consuming")

coughing = yes_no_input("Coughing")

shortness_breath = yes_no_input("Shortness of Breath")

swallowing = yes_no_input("Swallowing Difficulty")

chest_pain = yes_no_input("Chest Pain")


# -----------------------------
# Prediction button
# -----------------------------

if st.button("Predict", type="primary"):

    # Create dataframe
    client_data = pd.DataFrame([{
        "GENDER": gender,
        "AGE": age,
        "SMOKING": smoking,
        "YELLOW_FINGERS": yellow_fingers,
        "ANXIETY": anxiety,
        "PEER_PRESSURE": peer_pressure,
        "CHRONIC DISEASE": chronic_disease,
        "FATIGUE ": fatigue,
        "ALLERGY ": allergy,
        "WHEEZING": wheezing,
        "ALCOHOL CONSUMING": alcohol,
        "COUGHING": coughing,
        "SHORTNESS OF BREATH": shortness_breath,
        "SWALLOWING DIFFICULTY": swallowing,
        "CHEST PAIN": chest_pain
    }])


    # -----------------------------
    # Make prediction
    # -----------------------------

    prediction = model.predict(client_data)


    # -----------------------------
    # Display result
    # -----------------------------

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ Model Prediction: Lung Cancer")
    else:
        st.success("✅ Model Prediction: No Lung Cancer")

    # Optional: show entered values
    with st.expander("View Input Data"):
        st.dataframe(client_data)