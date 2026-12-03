
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="E. coli Resistance Prediction",
    page_icon="🦠",
    layout="centered"
)

# File paths
BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "best_ecoli_resistance_model.pkl"
DATA_PATH = BASE_DIR / "Ecoli_Resistance_Cleaned.csv"

FEATURES = [
    "Antibiotic",
    "Laboratory Typing Method",
    "Laboratory Typing Platform",
    "Vendor",
    "Testing Standard",
    "Testing Standard Year",
    "Evidence"
]

CATEGORICAL_FEATURES = [
    "Antibiotic",
    "Laboratory Typing Method",
    "Laboratory Typing Platform",
    "Vendor",
    "Testing Standard",
    "Evidence"
]

# Load model and reference data
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_reference_data():
    return pd.read_csv(DATA_PATH, low_memory=False)

try:
    model = load_model()
    reference = load_reference_data()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()

# Page title
st.title("🦠 E. coli Antibiotic Resistance Prediction")

st.write(
    "Enter laboratory testing information to classify "
    "an E. coli record as Resistant or Susceptible."
)

st.info(
    "Educational machine-learning demonstration only. "
    "This application must not be used for clinical "
    "or treatment decisions."
)

# Dynamic dropdown options
def get_options(column):
    values = (
        reference[column]
        .dropna()
        .astype(str)
        .value_counts()
        .index
        .tolist()
    )
    return ["Not recorded"] + values

def clean_value(value):
    return np.nan if value == "Not recorded" else value

with st.form("resistance_form"):

    st.subheader("Laboratory Testing Information")

    col1, col2 = st.columns(2)

    with col1:
        antibiotic = st.selectbox(
            "Antibiotic",
            get_options("Antibiotic")
        )

        method = st.selectbox(
            "Laboratory Typing Method",
            get_options("Laboratory Typing Method")
        )

        platform = st.selectbox(
            "Laboratory Typing Platform",
            get_options("Laboratory Typing Platform")
        )

    with col2:
        vendor = st.selectbox(
            "Vendor",
            get_options("Vendor")
        )

        standard = st.selectbox(
            "Testing Standard",
            get_options("Testing Standard")
        )

        evidence = st.selectbox(
            "Evidence",
            get_options("Evidence")
        )

    years = pd.to_numeric(
        reference["Testing Standard Year"],
        errors="coerce"
    ).dropna()

    default_year = int(years.median()) if not years.empty else 2021

    testing_year = st.number_input(
        "Testing Standard Year",
        min_value=1900,
        max_value=2100,
        value=default_year,
        step=1
    )

    submitted = st.form_submit_button(
        "Predict Resistance"
    )

# Prediction
if submitted:

    new_data = pd.DataFrame([{
        "Antibiotic": clean_value(antibiotic),
        "Laboratory Typing Method": clean_value(method),
        "Laboratory Typing Platform": clean_value(platform),
        "Vendor": clean_value(vendor),
        "Testing Standard": clean_value(standard),
        "Testing Standard Year": testing_year,
        "Evidence": clean_value(evidence)
    }], columns=FEATURES)

    try:
        prediction = model.predict(new_data)[0]

        st.success("Prediction Completed!")

        st.subheader("Predicted Resistance")

        if prediction == "Resistant":
            st.error("🔴 Resistant")
        else:
            st.success("🟢 Susceptible")

        st.write("Entered Information:")
        st.dataframe(new_data, use_container_width=True)

    except Exception as error:
        st.error(f"Prediction failed: {error}")

st.divider()

st.caption(
    "Model: K-Nearest Neighbours | "
    "Test accuracy: 82.61% | "
    "Resistant-class recall: 60%"
)
