from flask import Flask, request, jsonify, render_template_string
import joblib
import pandas as pd
from utils import FEATURES

app = Flask(__name__)
model = joblib.load("models/churn_model.pkl")

HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Churn Predictor</title>
  <style>
    body{font-family:system-ui, Arial; max-width:900px; margin:40px auto;}
    .card{padding:20px; border:1px solid #e5e7eb; border-radius:12px; box-shadow:0 4px 12px rgba(0,0,0,0.06);}
    .row{display:grid; grid-template-columns:repeat(3,1fr); gap:12px;}
    label{font-size:12px; color:#374151}
    input, select{width:100%; padding:8px; border:1px solid #d1d5db; border-radius:8px;}
    button{padding:10px 16px; border:0; border-radius:10px; background:#111827; color:#fff; cursor:pointer;}
    .pill{display:inline-block; padding:8px 12px; border-radius:999px; background:#111827; color:#fff;}
  </style>
</head>
<body>
  <h1>Customer Churn Predictor</h1>
  <p>Fill the fields and submit to get churn probability.</p>
  <div class="card">
    <form method="post" action="/predict-form">
      <div class="row">
        <div><label>gender</label><select name="gender"><option>Male</option><option>Female</option></select></div>
        <div><label>SeniorCitizen</label><select name="SeniorCitizen"><option>0</option><option>1</option></select></div>
        <div><label>Partner</label><select name="Partner"><option>Yes</option><option>No</option></select></div>
        <div><label>Dependents</label><select name="Dependents"><option>Yes</option><option>No</option></select></div>
        <div><label>tenure</label><input name="tenure" type="number" value="12" min="0" max="72"></div>
        <div><label>PhoneService</label><select name="PhoneService"><option>Yes</option><option>No</option></select></div>
        <div><label>MultipleLines</label><select name="MultipleLines"><option>No</option><option>Yes</option><option>No phone service</option></select></div>
        <div><label>InternetService</label><select name="InternetService"><option>Fiber optic</option><option>DSL</option><option>No</option></select></div>
        <div><label>OnlineSecurity</label><select name="OnlineSecurity"><option>No</option><option>Yes</option><option>No internet service</option></select></div>
        <div><label>OnlineBackup</label><select name="OnlineBackup"><option>No</option><option>Yes</option><option>No internet service</option></select></div>
        <div><label>DeviceProtection</label><select name="DeviceProtection"><option>No</option><option>Yes</option><option>No internet service</option></select></div>
        <div><label>TechSupport</label><select name="TechSupport"><option>No</option><option>Yes</option><option>No internet service</option></select></div>
        <div><label>StreamingTV</label><select name="StreamingTV"><option>No</option><option>Yes</option><option>No internet service</option></select></div>
        <div><label>StreamingMovies</label><select name="StreamingMovies"><option>No</option><option>Yes</option><option>No internet service</option></select></div>
        <div><label>Contract</label><select name="Contract"><option>Month-to-month</option><option>One year</option><option>Two year</option></select></div>
        <div><label>PaperlessBilling</label><select name="PaperlessBilling"><option>Yes</option><option>No</option></select></div>
        <div><label>PaymentMethod</label><select name="PaymentMethod">
          <option>Electronic check</option><option>Mailed check</option>
          <option>Bank transfer (automatic)</option><option>Credit card (automatic)</option></select></div>
        <div><label>MonthlyCharges</label><input name="MonthlyCharges" type="number" step="0.01" value="70"></div>
        <div><label>TotalCharges</label><input name="TotalCharges" type="number" step="0.01" value="800"></div>
      </div>
      <br><button type="submit">Predict</button>
    </form>
  </div>
  {% if prob is defined %}
    <p><strong>Churn probability:</strong> <span class="pill">{{ (prob*100)|round(2) }}%</span></p>
  {% endif %}
  <hr/>
  <p>API usage: <code>POST /predict</code> with JSON body of the same fields → returns probability.</p>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML)

@app.route("/predict-form", methods=["POST"])
def predict_form():
    payload = {k: request.form.get(k) for k in FEATURES}
    df = pd.DataFrame([payload])
    # cast numeric types
    for c in ["SeniorCitizen","tenure","MonthlyCharges","TotalCharges"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    prob = float(model.predict_proba(df)[0,1])
    return render_template_string(HTML, prob=prob)

@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.get_json(force=True)
    df = pd.DataFrame([data])
    for c in ["SeniorCitizen","tenure","MonthlyCharges","TotalCharges"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    prob = float(model.predict_proba(df)[0,1])
    pred = int(prob >= 0.5)
    return jsonify({"churn_probability": prob, "prediction": pred})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)
