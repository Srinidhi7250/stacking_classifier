import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# -----------------------------
# Load CSS
# -----------------------------
def load_css():
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# -----------------------------
# Load Model and Scaler
# -----------------------------
model = joblib.load("models/trained_stacking_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# -----------------------------
# App Title
# -----------------------------
st.title("Customer Churn Prediction System")
st.write("Predict whether a customer will leave the bank or stay.")

st.markdown("---")

st.subheader("Enter Customer Details")

# -----------------------------
# Inputs
# -----------------------------
credit_score = st.number_input("Credit Score", 300, 900, 650)

gender = st.selectbox("Gender", ["Male", "Female"])

age = st.number_input("Age", 18, 100, 35)

tenure = st.number_input("Tenure", 0, 10, 5)

balance = st.number_input("Balance", 0.0, 300000.0, 50000.0)

num_of_products = st.number_input("Number of Products", 1, 5, 1)

has_credit_card = st.selectbox("Has Credit Card", [0, 1])

is_active_member = st.selectbox("Is Active Member", [0, 1])

estimated_salary = st.number_input("Estimated Salary", 0.0, 300000.0, 50000.0)

geography = st.selectbox("Geography", ["France", "Germany", "Spain"])

# -----------------------------
# Encoding
# -----------------------------
gender_encoded = 1 if gender == "Male" else 0

geo_germany = 1 if geography == "Germany" else 0
geo_spain = 1 if geography == "Spain" else 0

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Churn"):

    input_data = pd.DataFrame({
        "CreditScore": [credit_score],
        "Gender": [gender_encoded],
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [num_of_products],
        "HasCrCard": [has_credit_card],
        "IsActiveMember": [is_active_member],
        "EstimatedSalary": [estimated_salary],
        "Geography_Germany": [geo_germany],
        "Geography_Spain": [geo_spain]
    })

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")

    if prediction == 1:
        st.error("⚠️ Customer is likely to churn.")
    else:
        st.success("✅ Customer is not likely to churn.")

    st.subheader("Prediction Confidence")
    st.write(f"Churn Probability: **{probability:.2%}**")