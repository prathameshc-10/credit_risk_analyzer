import streamlit as st
import pandas as pd
import joblib
import os

# Page Configuration
st.set_page_config(page_title="Credit Risk Analyzer")
st.title("Loan credit risk analyzer")
st.write("Determine loan eligibility based on Income and Loan amount")

# Load the model safely
model_path = os.path.join('models', 'credit_model.pkl')

if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    st.error("Model file not found! Please run train.py first")
    st.stop()

# User Inputs
st.sidebar.header("Applicant details")
income = st.sidebar.number_input("Annual income (Rs)", min_value=5000, value=50000, step=1000)
loan_amount = st.sidebar.number_input("Requested Loan Amount (Rs)", min_value=1000, value=15000, step=500)

# Prediction Logic
if st.button("Check Eligibility:"):
    # Prepare data for model
    input_df = pd.DataFrame([[income, loan_amount]], columns=["income", "loan_amount"])

    # Get prediction and probability
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0][1] # Probability of default (class 1)

    st.divider()

    if prediction == 0:
        st.success("Result: SAFE")
        st.write(f"The model suggests the applicant is likely to repay. (Risk probability: {probability:.2f}%)")

    else:
        st.error("Result: RISKY")
        st.write(f"The model suggests high risk of default. (Risk probability: {probability:.2f}%)")
