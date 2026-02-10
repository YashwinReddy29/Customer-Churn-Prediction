import pandas as pd
from sklearn.preprocessing import StandardScaler

def engineer_features(df, scale=True):
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

    if scale:
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df
