"""Small Streamlit interface for the saved LoanLens regression and risk models."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from loanlens_pipeline import prepare_predictors


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "processed" / "loanlens_train_clean.csv"
REGRESSION_MODEL_PATH = ROOT / "models" / "regression" / "best_regression.joblib"
CLASSIFICATION_MODEL_PATH = ROOT / "models" / "classification" / "best_classification.joblib"


@st.cache_resource
def load_artifacts():
    regression = joblib.load(REGRESSION_MODEL_PATH)
    classification = joblib.load(CLASSIFICATION_MODEL_PATH)
    return regression, classification


@st.cache_data
def load_reference_data():
    if TRAIN_PATH.exists():
        return pd.read_csv(TRAIN_PATH)
    return pd.DataFrame()


def main():
    st.set_page_config(page_title="LoanLens prediction", page_icon="🏦", layout="wide")
    st.title("LoanLens: interest rate and default risk")
    st.write("Enter borrower and loan details to see both model estimates.")

    if not REGRESSION_MODEL_PATH.exists() or not CLASSIFICATION_MODEL_PATH.exists():
        st.info("Train and save both models first by running `python loanlens_pipeline.py` from the project root.")
        return

    regression_artifact, classification_artifact = load_artifacts()
    reference = load_reference_data()
    defaults = reference.median(numeric_only=True).to_dict() if not reference.empty else {}

    categorical_options = {
        "employment": sorted(reference["employment"].dropna().astype(str).unique().tolist())
        if "employment" in reference else ["Salaried", "Business", "Self-employed", "Gig worker"],
        "loan_purpose": sorted(reference["loan_purpose"].dropna().astype(str).unique().tolist())
        if "loan_purpose" in reference else ["Home", "Education", "Personal", "Car", "Gold", "Business"],
    }

    st.caption("The app uses the feature preprocessing saved with the selected models. It does not make a lending decision.")
    with st.form("borrower_form"):
        applicant_col, credit_col, loan_col = st.columns(3)
        values = {}

        def add_numeric(column, label, step=1.0, disabled=False):
            default_value = float(defaults.get(column, 0.0))
            values[column] = st.number_input(label, value=default_value, step=step, disabled=disabled)

        with applicant_col:
            st.subheader("Applicant")
            add_numeric("age", "Age", 1.0)
            values["employment"] = st.selectbox("Employment", categorical_options["employment"])
            add_numeric("income_lakh", "Annual income (lakh)", 0.5)
            add_numeric("experience_yrs", "Work experience (years)", 1.0)
            add_numeric("dependents", "Dependents", 1.0)
            add_numeric("owns_house", "Owns a house (0/1)", 1.0)
            add_numeric("city_tier", "City tier", 1.0)
            add_numeric("bank_relationship_yrs", "Bank relationship (years)", 1.0)

        with credit_col:
            st.subheader("Credit profile")
            new_to_credit = st.checkbox("No credit history / missing score")
            values["is_new_to_credit"] = int(new_to_credit)
            add_numeric("credit_score", "Credit score", 1.0, disabled=new_to_credit)
            add_numeric("existing_emis", "Existing EMIs", 1.0)
            add_numeric("past_delinquencies", "Past delinquencies", 1.0)
            add_numeric("credit_utilisation_pct", "Credit utilisation (%)", 1.0)

        with loan_col:
            st.subheader("Loan request")
            values["loan_purpose"] = st.selectbox("Loan purpose", categorical_options["loan_purpose"])
            add_numeric("loan_amount_lakh", "Loan amount (lakh)", 0.5)
            add_numeric("tenure_months", "Tenure (months)", 1.0)

        submitted = st.form_submit_button("Estimate both targets", type="primary")

    if submitted:
        borrower = prepare_predictors(pd.DataFrame([values]))
        rate = float(regression_artifact["pipeline"].predict(borrower)[0])
        default_model = classification_artifact["pipeline"]
        positive_class = list(default_model.classes_).index(1)
        risk = float(default_model.predict_proba(borrower)[0, positive_class])
        left, right = st.columns(2)
        left.metric("Estimated interest rate", f"{rate:.2f}%")
        right.metric("Estimated 12-month default probability", f"{risk:.1%}")
        st.caption(
            f"Selected regression model: {regression_artifact['model_name']} · "
            f"Selected classification model: {classification_artifact['model_name']}"
        )


if __name__ == "__main__":
    main()

