from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

with open("model_xgb.pkl", "rb") as f:
    model = pickle.load(f)

with open("feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

@app.route("/")
def home():
    return "API PREDIKSI AKTIF"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    try:
        input_data = pd.DataFrame([{
            "listed_price": float(data["listed_price"]),
            "discounted_price": float(data["discounted_price"]),
            "price_gap": float(data["price_gap"]),
            "stok": float(data["stok"]),
            "promo_aktif": int(data["promo_aktif"])
        }])

        pred_log = model.predict(input_data)[0]
        pred = np.expm1(pred_log)

        return jsonify({
            "prediksi_penjualan": float(pred)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))  
    app.run(host="0.0.0.0", port=port)

