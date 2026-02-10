# Customer Churn Prediction System

An end-to-end, production-grade machine learning system for predicting customer churn with built-in monitoring and experiment tracking.

---

## 🚀 Overview

This project demonstrates a complete ML lifecycle:
- Model training and selection
- Experiment tracking
- Drift detection
- Production inference
- Containerized deployment

The system is designed to be **dataset-agnostic**, **monitorable**, and **extensible**.

---

## 🧠 Architecture

**Training**
- Multiple models trained (Logistic Regression, Random Forest, XGBoost)
- Best model selected using ROC-AUC
- Feature schema persisted for inference safety
- Experiments tracked with MLflow

**Inference**
- FastAPI for production predictions
- Streamlit UI for interactive analysis
- Feature alignment enforced at prediction time

**Monitoring**
- Data drift detection using statistical feature comparison
- Drift surfaced in both UI and API
- Concept drift awareness built into design

---

## 📊 Experiment Tracking (MLflow)

MLflow is used to track:
- Model parameters
- Evaluation metrics
- Artifacts
- Run comparisons

### Launch MLflow UI
```bash
mlflow ui
