import streamlit as st
import pandas as pd
import joblib

model = joblib.load("loan_random_forest.pkl")

st.set_page_config(
    page_title="Loan Approval Prediction System",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Approval Prediction System")

st.write("Enter customer details below")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=35
)

income = st.number_input(
    "Income",
    min_value=0.0,
    value=50000.0
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0.0,
    value=20000.0
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=850,
    value=700
)

months_employed = st.number_input(
    "Months Employed",
    min_value=0,
    value=60
)

num_credit_lines = st.number_input(
    "Number of Credit Lines",
    min_value=0,
    value=5
)

interest_rate = st.number_input(
    "Interest Rate",
    min_value=0.0,
    value=10.0
)

loan_term = st.number_input(
    "Loan Term (Months)",
    min_value=1,
    value=36
)

dti_ratio = st.number_input(
    "DTI Ratio",
    min_value=0.0,
    value=20.0
)

education = st.selectbox(
    "Education",
    [
        "High School",
        "Bachelor's",
        "Master's",
        "PhD"
    ]
)

employment_type = st.selectbox(
    "Employment Type",
    [
        "Full-time",
        "Part-time",
        "Self-employed",
        "Unemployed"
    ]
)

marital_status = st.selectbox(
    "Marital Status",
    [
        "Single",
        "Married",
        "Divorced"
    ]
)

has_mortgage = st.selectbox(
    "Has Mortgage",
    ["No","Yes"]
)

has_dependents = st.selectbox(
    "Has Dependents",
    ["No","Yes"]
)

loan_purpose = st.selectbox(
    "Loan Purpose",
    [
        "Home",
        "Auto",
        "Business",
        "Education",
        "Personal"
    ]
)

has_cosigner = st.selectbox(
    "Has Co-Signer",
    ["No","Yes"]
)

if st.button("Predict Loan Risk"):

    education_map = {
        "High School":0,
        "Bachelor's":1,
        "Master's":2,
        "PhD":3
    }

    employment_map = {
        "Full-time":0,
        "Part-time":1,
        "Self-employed":2,
        "Unemployed":3
    }

    marital_map = {
        "Single":0,
        "Married":1,
        "Divorced":2
    }

    mortgage_map = {
        "No":0,
        "Yes":1
    }

    dependents_map = {
        "No":0,
        "Yes":1
    }

    cosigner_map = {
        "No":0,
        "Yes":1
    }

    purpose_map = {
        "Home":0,
        "Auto":1,
        "Business":2,
        "Education":3,
        "Personal":4
    }

    features = pd.DataFrame([[
        age,
        income,
        loan_amount,
        credit_score,
        months_employed,
        num_credit_lines,
        interest_rate,
        loan_term,
        dti_ratio,
        education_map[education],
        employment_map[employment_type],
        marital_map[marital_status],
        mortgage_map[has_mortgage],
        dependents_map[has_dependents],
        purpose_map[loan_purpose],
        cosigner_map[has_cosigner]
    ]], columns=[
        'Age',
        'Income',
        'LoanAmount',
        'CreditScore',
        'MonthsEmployed',
        'NumCreditLines',
        'InterestRate',
        'LoanTerm',
        'DTIRatio',
        'Education',
        'EmploymentType',
        'MaritalStatus',
        'HasMortgage',
        'HasDependents',
        'LoanPurpose',
        'HasCoSigner'
    ])

    prediction = model.predict(features)[0]

    probability = model.predict_proba(features)[0][1] * 100

    if probability >= 75:
        risk = "HIGH RISK"
    elif probability >= 40:
        risk = "MEDIUM RISK"
    else:
        risk = "LOW RISK"

    st.subheader("Prediction Result")

    st.write(
        "Default Probability:",
        f"{probability:.2f}%"
    )

    st.write(
        "Risk Level:",
        risk
    )

    if prediction == 1:
        st.error(
            "Loan likely to Default ❌"
        )
    else:
        st.success(
            "Loan likely to be Approved ✅"
        )