from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

model = joblib.load("heart_pipeline.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    data = {
        "age": float(request.form['age']),
        "sex": request.form['sex'],
        "cp": float(request.form['cp']),
        "trestbps": float(request.form['trestbps']),
        "chol": float(request.form['chol']),
        "fbs": float(request.form['fbs']),
        "restecg": float(request.form['restecg']),
        "thalch": float(request.form['thalch']),
        "exang": float(request.form['exang']),
        "oldpeak": float(request.form['oldpeak']),
        "slope": float(request.form['slope']),
        "ca": float(request.form['ca']),
        "thal": request.form['thal']
    }

    input_df = pd.DataFrame([data])

    # Prediction probability
    prob = model.predict_proba(input_df)[0]

    risk = round(max(prob) * 100, 2)

    prediction = model.predict(input_df)[0]

    result = "❤️ Heart Disease Detected" if prediction != 0 else "💚 No Heart Disease"

    return render_template(
        "index.html",
        prediction_text=result,
        risk_text=f"Risk Probability: {risk}%"
    )

if __name__ == "__main__":
    app.run(debug=True)