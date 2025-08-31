from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = [
    "gender","SeniorCitizen","Partner","Dependents","tenure",
    "PhoneService","MultipleLines","InternetService","OnlineSecurity",
    "OnlineBackup","DeviceProtection","TechSupport","StreamingTV",
    "StreamingMovies","Contract","PaperlessBilling","PaymentMethod",
    "MonthlyCharges","TotalCharges"
]
TARGET = "Churn"

def load_data(path: str = "data/telco_churn.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    # fix potential numeric parsing issues
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df

def split(df: pd.DataFrame, test_size=0.2, random_state=42) -> Tuple[pd.DataFrame, ...]:
    X = df[FEATURES].copy()
    y = df[TARGET].map({"Yes":1, "No":0})
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
