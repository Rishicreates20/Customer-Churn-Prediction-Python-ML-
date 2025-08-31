import sys
import joblib
import pandas as pd
from utils import FEATURES

"""
Usage:
python src/predict.py data/telco_churn.csv
(or any csv with the same FEATURES columns)
"""

def main():
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <input_csv>")
        sys.exit(1)

    model = joblib.load("models/churn_model.pkl")
    df = pd.read_csv(sys.argv[1])

    # Keep only required columns
    X = df[FEATURES].copy()
    proba = model.predict_proba(X)[:,1]
    pred = (proba >= 0.5).astype(int)

    out = df.copy()
    out["churn_prob"] = proba.round(4)
    out["churn_pred"] = pred
    out.to_csv("predictions.csv", index=False)
    print("Saved predictions.csv")

if __name__ == "__main__":
    main()
