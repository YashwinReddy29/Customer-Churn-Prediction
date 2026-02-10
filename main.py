import json
import joblib
import yaml
import os
import mlflow
import mlflow.sklearn
import warnings

warnings.filterwarnings(
    "ignore",
    message=".*artifact_path.*"
)

warnings.filterwarnings(
    "ignore",
    message=".*pickle or cloudpickle format.*"
)

from src.data_preprocessing import load_and_preprocess_data
from src.model_factory import get_model
from src.evaluate_model import evaluate_model
from src.logger import logger
from monitoring.data_drift import save_training_stats

BEST_MODEL_PATH = "models/best_model.pkl"
FEATURES_PATH = "models/features.json"
METRICS_PATH = "models/metrics.json"

def main():
    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    mlflow.set_experiment("Customer Churn Prediction")

    X_train, X_test, y_train, y_test = load_and_preprocess_data("data/raw/churn.csv")

    save_training_stats(X_train)

    os.makedirs("models", exist_ok=True)

    # Save feature schema
    with open(FEATURES_PATH, "w") as f:
        json.dump(list(X_train.columns), f)

    best_auc = 0
    best_model = None
    all_metrics = {}

    for model_name in config["models"]:
        with mlflow.start_run(run_name=model_name):
            logger.info(f"Training model: {model_name}")

            model = get_model(model_name)
            model.fit(X_train, y_train)

            metrics = evaluate_model(model, X_test, y_test)
            all_metrics[model_name] = metrics

            # Log metrics
            for k, v in metrics.items():
                mlflow.log_metric(k, v)

            mlflow.log_param("model_name", model_name)
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model"
            )

            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_model = model

    joblib.dump(best_model, BEST_MODEL_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=4)

    logger.info(f"Best model saved (ROC-AUC={best_auc:.4f})")

if __name__ == "__main__":
    main()
