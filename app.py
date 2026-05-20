import streamlit as st
import joblib 
import numpy as np

#load trained model
model = joblib.load("model.pkl")

# Page configuration
st.set_page_config(page_title="GlycoAID", page_icon="🩺", layout="centered")

# Header
st.title("🩺GlycoAID")
st.subheader("AI Powered Diabetes Risk Prediction System")
st.markdown("---")

# Sidebar
st.sidebar.title("About This App")
st.sidebar.info(
    "GlcoAID uses Machine Learning to predict diabetes risk "
    "based on medical indicators."
)
st.sidebar.warning(
    "❌ This is not a medical diagnosis tool."
)
# Input fields
st.write("### Enter user Information")
pregnancies = float(st.text_input("Pregnancies", "1"))
glucose = float(st.text_input("Glucose Level", "100"))
blood_pressure = float(st.text_input("Blood Pressure", "70"))
skin_thickness = float(st.text_input("Skin Thickness", "20"))
insulin = float(st.text_input("Insulin Level", "80"))
bmi = float(st.text_input("BMI", "25"))
dpf = float(st.text_input("Diabetes Pedigree Function", "0.5"))
age = float(st.text_input("Age", "30"))

st.markdown("---")

#Prediction button
if st.button("Predict Diabetes Risk"):
    input_data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
    ]])
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    risk = probability[0][1] * 100

    st.write("### Prediction Result")

    if prediction[0] == 1:
        st.error("High Risk of Diabetes")
        st.write(f"Diabetes Risk Probability: {risk:.2f}%")
        st.progress(int(risk))
    else:
        st.success("Low Risk of Diabetes")
        st.write(f"Diabetes Risk Probability: {risk:.2f}%")
        st.progress(int(risk))

    st.info(
        " Key factors influencing diabetes risk include glucose level, BMI and age."
)
    # Footer
    st.markdown("---")
    st.caption("Built for educational purposes using Machine Learning ")