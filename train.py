import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
from pathlib import Path
from utils import load_data, split, FEATURES

def build_pipeline(X: pd.DataFrame) -> Pipeline:
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols)
        ]
    )

    clf = LogisticRegression(max_iter=200, n_jobs=None)

    pipe = Pipeline(steps=[
        ("preprocess", pre),
        ("model", clf)
    ])
    return pipe

def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split(df)

    pipe = build_pipeline(X_train)
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:,1]

    print("AUC:", roc_auc_score(y_test, proba).round(4))
    print(classification_report(y_test, preds, target_names=["No Churn","Churn"]))

    Path("models").mkdir(exist_ok=True, parents=True)
    joblib.dump(pipe, "models/churn_model.pkl")
    print("Saved model to models/churn_model.pkl")

if __name__ == "__main__":
    main()
