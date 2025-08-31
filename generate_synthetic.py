import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N = 7000

# Categorical features
genders = np.random.choice(["Male", "Female"], N)
partners = np.random.choice(["Yes", "No"], N, p=[0.45, 0.55])
dependents = np.random.choice(["Yes", "No"], N, p=[0.35, 0.65])
phone_service = np.random.choice(["Yes", "No"], N, p=[0.9, 0.1])
multiple_lines = np.where(phone_service == "No",
                          "No phone service",
                          np.random.choice(["Yes", "No"], N, p=[0.4, 0.6]))
internet_service = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.4, 0.5, 0.1])
online_security = np.where(internet_service == "No", "No internet service",
                           np.random.choice(["Yes", "No"], N, p=[0.4, 0.6]))
online_backup = np.where(internet_service == "No", "No internet service",
                         np.random.choice(["Yes", "No"], N, p=[0.45, 0.55]))
device_protection = np.where(internet_service == "No", "No internet service",
                             np.random.choice(["Yes", "No"], N, p=[0.45, 0.55]))
tech_support = np.where(internet_service == "No", "No internet service",
                        np.random.choice(["Yes", "No"], N, p=[0.35, 0.65]))
streaming_tv = np.where(internet_service == "No", "No internet service",
                        np.random.choice(["Yes", "No"], N, p=[0.5, 0.5]))
streaming_movies = np.where(internet_service == "No", "No internet service",
                            np.random.choice(["Yes", "No"], N, p=[0.5, 0.5]))
contract = np.random.choice(["Month-to-month", "One year", "Two year"], N, p=[0.58, 0.22, 0.20])
paperless_billing = np.where(contract == "Month-to-month",
                             np.random.choice(["Yes", "No"], N, p=[0.75, 0.25]),
                             np.random.choice(["Yes", "No"], N, p=[0.4, 0.6]))
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    N, p=[0.35, 0.15, 0.25, 0.25]
)

# Numeric features
tenure = np.clip(
    (np.random.gamma(shape=2.5, scale=8, size=N)).astype(int), 0, 72
)
monthly_charges = np.round(
    20
    + (internet_service != "No").astype(int) * np.random.uniform(20, 60, N)
    + (phone_service == "Yes").astype(int) * np.random.uniform(5, 25, N)
    + (streaming_tv == "Yes").astype(int) * np.random.uniform(5, 15, N)
    + (streaming_movies == "Yes").astype(int) * np.random.uniform(5, 15, N),
    2,
)
total_charges = np.round(monthly_charges * tenure + np.random.uniform(-10, 10, N), 2)
total_charges = np.where(tenure == 0, 0.0, total_charges)

# Churn generation (probabilistic)
logit = (
    -0.7
    + 0.035 * (70 - tenure)
    + 0.03 * (monthly_charges - 50)
    + 0.6 * (contract == "Month-to-month").astype(int)
    + 0.35 * (payment_method == "Electronic check").astype(int)
    + 0.25 * (paperless_billing == "Yes").astype(int)
    - 0.25 * (tech_support == "Yes").astype(int)
)
prob = 1 / (1 + np.exp(-logit))
churn = np.where(np.random.rand(N) < prob, "Yes", "No")

df = pd.DataFrame({
    "gender": genders,
    "SeniorCitizen": np.random.choice([0, 1], N, p=[0.85, 0.15]),
    "Partner": partners,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Churn": churn
})

Path("data").mkdir(parents=True, exist_ok=True)
out = Path("data/telco_churn.csv")
df.to_csv(out, index=False)
print(f"Saved {out} with shape {df.shape}")
