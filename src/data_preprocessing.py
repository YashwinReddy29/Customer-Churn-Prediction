import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder

def load_config():
    with open("config/config.yaml") as f:
        return yaml.safe_load(f)

def load_and_preprocess_data(path):
    config = load_config()

    df = pd.read_csv(path)

    # Drop unwanted columns
    df.drop(columns=config['data'].get('drop_columns', []),
            errors="ignore",
            inplace=True)

    target_col = config['data']['target_column']

    # --------- TARGET ENCODING (CRITICAL FIX) ----------
    if df[target_col].dtype == "object":
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col])
        # Example: No -> 0, Yes -> 1

    # --------- FEATURE ENCODING ----------
    X = pd.get_dummies(df.drop(target_col, axis=1))
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config['training']['test_size'],
        random_state=config['training']['random_state'],
        stratify=y
    )

    # --------- HANDLE IMBALANCE ----------
    if config['preprocessing']['handle_imbalance']:
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test
