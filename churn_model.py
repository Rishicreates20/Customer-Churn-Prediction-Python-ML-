# churn_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ----------------------------
# 1. Load Dataset
# ----------------------------
# Example dataset: telco_customer_churn.csv (make sure it's in the same folder)
# You can replace with your dataset path
df = pd.read_csv("kaggle kernels output ybifoundation/telecom-customer-churn-prediction -p /path/to/dest")

print("Dataset Loaded ✅")
print(df.head())

# ----------------------------
# 2. Data Preprocessing
# ----------------------------

# Drop customerID if present
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

# Handle missing values
df.replace(" ", np.nan, inplace=True)
df.dropna(inplace=True)

# Encode categorical features
for column in df.select_dtypes(include=["object"]).columns:
    if df[column].nunique() == 2:
        df[column] = LabelEncoder().fit_transform(df[column])
    else:
        df = pd.get_dummies(df, columns=[column])

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Standardize numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ----------------------------
# 3. Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ----------------------------
# 4. Train Models
# ----------------------------

# Logistic Regression
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Support Vector Machine
svm_model = SVC(kernel="rbf", probability=True, random_state=42)
svm_model.fit(X_train, y_train)

# ----------------------------
# 5. Evaluate Models
# ----------------------------
models = {
    "Logistic Regression": log_reg,
    "Random Forest": rf,
    "SVM": svm_model
}

for name, model in models.items():
    y_pred = model.predict(X_test)
    print(f"\n🔹 {name} Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

# ----------------------------
# 6. Save Best Model
# ----------------------------
# Let's assume Random Forest performs best
joblib.dump(rf, "churn_model.pkl")
print("\n✅ Model saved as churn_model.pkl")
