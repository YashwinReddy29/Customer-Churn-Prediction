import sys
import os

# ===============================
# Fix PYTHONPATH for Streamlit
# ===============================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import streamlit as st
import pandas as pd
import joblib

from src.utils import align_features
from monitoring.data_drift import detect_drift

# ===============================
# Constants
# ===============================
MODEL_PATH = "models/best_model.pkl"
FEATURES_PATH = "models/features.json"

# ===============================
# UI Config
# ===============================
st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide"
)

st.title("📊 Customer Churn Prediction System")
st.markdown(
    """
    Upload a customer dataset to:
    - Predict churn
    - Detect data drift
    - Download results
    """
)

# ===============================
# Load Model Safely
# ===============================
if not os.path.exists(MODEL_PATH):
    st.error("❌ Trained model not found. Please run `python main.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# ===============================
# File Upload
# ===============================
uploaded_file = st.file_uploader(
    "Upload Customer Dataset (CSV)",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Uploaded Data Preview")
    st.dataframe(df.head())

    try:
        # ===============================
        # Feature Alignment
        # ===============================
        X_aligned = align_features(df, FEATURES_PATH)

        # ===============================
        # Prediction
        # ===============================
        predictions = model.predict(X_aligned)
        df["Churn_Prediction"] = predictions

        st.subheader("✅ Prediction Results")
        st.dataframe(df.head())

        # ===============================
        # Drift Detection
        # ===============================
        st.subheader("📉 Data Drift Monitoring")

        drift_report = detect_drift(X_aligned)

        drifted_features = {
            k: v for k, v in drift_report.items()
            if v["drifted"]
        }

        if drifted_features:
            st.warning("⚠️ Data drift detected in the following features:")
            st.json(drifted_features)
        else:
            st.success("✅ No significant data drift detected")

        # ===============================
        # Download Results
        # ===============================
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Predictions",
            data=csv,
            file_name="churn_predictions.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
