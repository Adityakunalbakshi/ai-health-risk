import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Load model
with open("health_model.pkl", "rb") as file:
    model = pickle.load(file)

# Title
st.title("🩺 AI Health Risk Prediction System")

st.write("Enter patient health details below:")

# Inputs
age = st.number_input("Age", min_value=1, max_value=120)
bp = st.number_input("Blood Pressure", min_value=50, max_value=250)
glucose = st.number_input("Glucose Level", min_value=50, max_value=400)
bmi = st.number_input("BMI", min_value=10.0, max_value=200.0, step=0.1)
cholesterol = st.number_input("Cholesterol", min_value=100, max_value=500)

# BMI Category Function
def bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"

# Predict button
if st.button("Predict Risk"):

    input_data = pd.DataFrame(
        [[age, bp, glucose, bmi, cholesterol]],
        columns=["age", "bp", "glucose", "bmi", "cholesterol"]
    )

    result = model.predict(input_data)[0]

    st.subheader("🔍 Prediction Result")

    # Color output
    if result == "Low":
        st.success(f"Risk Level: {result}")
    elif result == "Medium":
        st.warning(f"Risk Level: {result}")
    else:
        st.error(f"Risk Level: {result}")

    # BMI category
    category = bmi_category(bmi)
    st.write(f"📊 BMI Category: **{category}**")

    # Suggestion
    if result == "Low":
        st.write("✅ Maintain healthy lifestyle.")
    elif result == "Medium":
        st.write("⚠️ Monitor your health regularly.")
    else:
        st.write("❗ Consult a doctor immediately.")

    # Graph
    st.subheader("📈 Health Data Overview")

    labels = ["BP", "Glucose", "BMI", "Cholesterol"]
    values = [bp, glucose, bmi, cholesterol]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    ax.set_title("Patient Health Metrics")

    st.pyplot(fig)