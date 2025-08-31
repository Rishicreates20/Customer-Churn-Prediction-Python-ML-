# Customer Churn Prediction (Python + ML)

End-to-end churn prediction: synthetic Telco-style dataset → model training (scikit-learn) → batch prediction → Flask web + API.

## Project Tree
See repository structure in the root message.

## Quickstart

```bash
# 1) Create venv (optional)
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)

# 2) Install deps
pip install -r requirements.txt

# 3) Generate synthetic dataset
python data/generate_synthetic.py

# 4) Train model
python src/train.py

# 5) Batch predict (optional)
python src/predict.py data/telco_churn.csv

# 6) Run Flask app (form + API)
python src/serve.py
