import pandas as pd
import json
import numpy as np

STATS_PATH = "monitoring/train_stats.json"

def compute_stats(df: pd.DataFrame):
    stats = {}
    for col in df.columns:
        stats[col] = {
            "mean": df[col].mean(),
            "std": df[col].std()
        }
    return stats

def save_training_stats(X_train):
    stats = compute_stats(X_train)
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=4)

def detect_drift(new_df: pd.DataFrame, threshold=0.2):
    with open(STATS_PATH) as f:
        train_stats = json.load(f)

    drift_report = {}

    for col in train_stats:
        if col not in new_df.columns:
            continue

        train_mean = train_stats[col]["mean"]
        new_mean = new_df[col].mean()

        drift = abs(train_mean - new_mean) / (abs(train_mean) + 1e-6)

        drift_report[col] = {
            "train_mean": train_mean,
            "new_mean": new_mean,
            "drift_score": drift,
            "drifted": drift > threshold
        }

    return drift_report
