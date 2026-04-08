from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

model = joblib.load("model.pkl")
preprocessor = joblib.load("preprocessor.pkl")


def generate_recommendations(data, prob):
    recs = []

    # 🔴 HIGH RISK (Priority actions)
    if prob > 0.7:
        recs.append("🚨 Immediate retention action required (high churn risk).")
        recs.append("📞 Contact customer with personalized retention offer.")

    # 💰 Pricing Strategy
    if data['MonthlyCharges'] > 80:
        recs.append("💰 Offer discount or suggest a more affordable plan.")

    # 🎁 Customer Engagement
    if data['tenure'] < 12:
        recs.append("🎁 Provide onboarding benefits and engagement programs.")

    # 📄 Contract Optimization
    if data['Contract'] == "Month-to-month":
        recs.append("📄 Encourage switching to long-term contract with incentives.")

    # 🌐 Service Bundling
    if data['InternetService'] == "Fiber optic":
        recs.append("🌐 Offer bundled services to improve value perception.")

    # 💳 Payment Improvement
    if data['PaymentMethod'] == "Electronic check":
        recs.append("💳 Promote automatic payment methods for better retention.")

    # 🛠️ Service Upsell
    if data['TechSupport'] == "No":
        recs.append("🛠️ Offer free or discounted tech support.")

    if data['OnlineSecurity'] == "No":
        recs.append("🔒 Promote security add-ons to increase engagement.")

    # 🟢 LOW RISK (Loyalty)
    if prob < 0.3:
        recs.append("✅ Reward loyalty with exclusive offers or benefits.")

    return recs


@app.route("/")
def home():
    return "Churn API Running"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        default_data = {
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'No',
            'Dependents': 'No',
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'PaperlessBilling': 'Yes'
        }

        full_data = {**default_data, **data}

        # 🚫 BLOCK INVALID TOTAL CHARGES
        tenure = float(full_data['tenure'])
        monthly = float(full_data['MonthlyCharges'])
        total = float(full_data['TotalCharges'])

        expected_total = tenure * monthly

        if tenure > 0 and abs(total - expected_total) > expected_total * 0.7:
            return jsonify({
                "error": "Total Charges inconsistent with tenure and monthly charges."
            })

        # MODEL
        df = pd.DataFrame([full_data])
        processed = preprocessor.transform(df)

        prob = model.predict_proba(processed)[0][1]

        if prob is None or pd.isna(prob):
            prob = 0.0

        prob = float(prob)

        # Risk
        if prob < 0.3:
            risk = "Low"
        elif prob < 0.6:
            risk = "Medium"
        else:
            risk = "High"

        # Confidence
        if prob > 0.7:
            confidence = "High"
        elif prob > 0.5:
            confidence = "Medium"
        else:
            confidence = "Low"

        recs = generate_recommendations(full_data, prob)

        return jsonify({
            "risk_level": risk,
            "probability": prob,
            "confidence": confidence,
            "recommendations": recs
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)