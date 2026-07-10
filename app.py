from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "models", "hdi_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
FEATURES = joblib.load(os.path.join(BASE_DIR, "models", "features.pkl"))


def categorize(score):
    if score < 0.550:
        return "Low"
    elif score < 0.700:
        return "Medium"
    elif score < 0.800:
        return "High"
    else:
        return "Very High"


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        life_expectancy = float(request.form["life_expectancy"])
        mean_years_schooling = float(request.form["mean_years_schooling"])
        expected_years_schooling = float(request.form["expected_years_schooling"])
        gni_per_capita = float(request.form["gni_per_capita"])
    except (KeyError, ValueError):
        return render_template("index.html", error="Please enter valid numeric values for all fields.")

    features = pd.DataFrame([[life_expectancy, mean_years_schooling,
                               expected_years_schooling, gni_per_capita]],
                             columns=FEATURES)
    features_scaled = scaler.transform(features)
    predicted_score = float(model.predict(features_scaled)[0])
    predicted_score = round(min(max(predicted_score, 0), 1), 3)
    category = categorize(predicted_score)

    return render_template(
        "result.html",
        score=predicted_score,
        category=category,
        life_expectancy=life_expectancy,
        mean_years_schooling=mean_years_schooling,
        expected_years_schooling=expected_years_schooling,
        gni_per_capita=gni_per_capita,
    )


if __name__ == "__main__":
    app.run(debug=True)
