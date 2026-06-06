from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model + scaler on startup
BASE = os.path.dirname(__file__)
model  = joblib.load(os.path.join(BASE, "xgb_3sensor.pkl"))
scaler = joblib.load(os.path.join(BASE, "scaler_3sensor.pkl"))

# ── Health check ──────────────────────────────────────────
@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "XGBoost 3-Sensor NIR Glucometer"})

# ── Predict ───────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # Validate input
    required = ["v940", "v1050", "v1200"]
    missing  = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        X = np.array([[float(data["v940"]),
                       float(data["v1050"]),
                       float(data["v1200"])]])
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400

    X_scaled = scaler.transform(X)
    glucose  = model.predict(X_scaled)[0]

    return jsonify({
        "glucose_mg_dl": round(float(glucose), 2),
        "unit": "mg/dL",
        "note": "Research model — LOO-CV MAE 12.4 mg/dL, Zone A 78.4%"
    })

if __name__ == "__main__":
    app.run(debug=False, port=5000)
