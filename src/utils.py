import json
import pandas as pd

def align_features(df: pd.DataFrame, features_path: str) -> pd.DataFrame:
    """
    Align input DataFrame to training-time feature space
    """
    with open(features_path, "r") as f:
        expected_features = json.load(f)

    # One-hot encode
    df_encoded = pd.get_dummies(df)

    # Identify missing and extra columns
    missing_cols = set(expected_features) - set(df_encoded.columns)
    extra_cols = set(df_encoded.columns) - set(expected_features)

    # Add missing columns in ONE operation (⚡ fast)
    if missing_cols:
        missing_df = pd.DataFrame(
            0,
            index=df_encoded.index,
            columns=list(missing_cols)
        )
        df_encoded = pd.concat([df_encoded, missing_df], axis=1)

    # Drop unseen columns
    if extra_cols:
        df_encoded = df_encoded.drop(columns=list(extra_cols))

    # Ensure correct column order
    df_encoded = df_encoded[expected_features]

    # Defragment memory (important for APIs)
    return df_encoded.copy()
