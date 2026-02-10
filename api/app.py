import sys
import os

# ===============================
# Fix PYTHONPATH for Docker / API
# ===============================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from fastapi import FastAPI, HTTPException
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
# App Initialization
# ===============================
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production-grade churn prediction with drift detection",
    version="1.0.0"
)

# ===============================
# Load Model Safely
# ===============================
if not os.path.exists(MODEL_PATH):
    raise RuntimeError("Model not found. Run `python main.py` before starting API.")

model = joblib.load(MODEL_PATH)

# ===============================
# Health Check
# ===============================
@app.get("/health")
def health():
    return {"status": "ok"}

# ===============================
# Prediction Endpoint
# ===============================
@app.post("/predict")
def predict(data: dict):
    try:
        df = pd.DataFrame([data])
        X_aligned = align_features(df, FEATURES_PATH)

        prediction = model.predict(X_aligned)[0]

        return {
            "churn_prediction": int(prediction)
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ===============================
# Prediction + Drift Monitoring
# ===============================
@app.post("/predict-with-monitoring")
def predict_with_monitoring(data: dict):
    try:
        df = pd.DataFrame([data])
        X_aligned = align_features(df, FEATURES_PATH)

        prediction = model.predict(X_aligned)[0]
        drift_report = detect_drift(X_aligned)

        return {
            "churn_prediction": int(prediction),
            "drift_report": drift_report
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
