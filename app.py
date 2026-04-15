# -*- coding: utf-8 -*-
from flask import Flask, jsonify, render_template, request

from model_pipeline import predict as predict_health


app = Flask(__name__)
# Preserve Unicode characters (including emoji) in JSON responses.
app.json.ensure_ascii = False


def _safe_float(value):
    return float(value)


def _validate_payload(data):
    required = [
        "age",
        "gender",
        "height",
        "weight",
        "sleep",
        "water",
        "activity",
        "diet",
        "stress",
        "smoking",
        "alcohol",
    ]
    for key in required:
        if key not in data or data[key] in (None, ""):
            return f"Missing required field: {key}"
    return None


def _prepare_features(data):
    # Keep lightweight payload parsing in Flask for:
    # - validation
    # - suggestion generation
    # Real ML preprocessing/training/prediction now lives in model_pipeline.py.
    age = _safe_float(data["age"])
    height = _safe_float(data["height"])
    weight = _safe_float(data["weight"])
    sleep = _safe_float(data["sleep"])
    water = _safe_float(data["water"])
    stress = _safe_float(data["stress"])

    if height <= 0:
        raise ValueError("Height must be greater than 0")
    if any(v < 0 for v in [age, weight, sleep, water, stress]):
        raise ValueError("Numeric values cannot be negative")

    # BMI is engineered from height and weight; this keeps frontend and model aligned.
    bmi = weight / ((height / 100) ** 2)

    gender = str(data["gender"]).lower()
    activity = str(data["activity"]).lower()
    diet = str(data["diet"]).lower()

    if activity not in {"low", "medium", "high"}:
        raise ValueError("Invalid activity value")
    if diet not in {"poor", "moderate", "good"}:
        raise ValueError("Invalid diet value")

    smoking = 1 if bool(data["smoking"]) else 0
    alcohol = 1 if bool(data["alcohol"]) else 0

    return {
        "age": age,
        "bmi": bmi,
        "sleep": sleep,
        "water": water,
        "stress": stress,
        "activity": activity,
        "diet": diet,
        "smoking": smoking,
        "alcohol": alcohol,
        "gender": gender,
    }


def _apply_rule_tweaks(base_probs, context):
    probs = base_probs.copy()
    adjustments = [0.0, 0.0, 0.0]

    if context["stress"] >= 8:
        adjustments[2] += 0.06
        adjustments[0] -= 0.03
    elif context["stress"] <= 3:
        adjustments[0] += 0.04

    if context["sleep"] >= 8:
        adjustments[0] += 0.05
        adjustments[2] -= 0.03
    elif context["sleep"] < 6:
        adjustments[2] += 0.04

    if context["smoking"] == 1:
        adjustments[2] += 0.07
        adjustments[0] -= 0.04

    if context["alcohol"] == 1:
        adjustments[2] += 0.04
        adjustments[0] -= 0.02

    if context["activity"] == "high":
        adjustments[0] += 0.03
        adjustments[2] -= 0.02

    if context["diet"] == "good":
        adjustments[0] += 0.03
    elif context["diet"] == "poor":
        adjustments[2] += 0.04

    probs += adjustments
    probs = probs.clip(min=0.001)
    probs = probs / probs.sum()
    return probs


def _build_suggestions(risk, context):
    suggestions = []
    if context["stress"] >= 7:
        suggestions.append("Moderate to high stress detected. Try daily breathing or relaxation techniques.")
    if context["sleep"] < 7:
        suggestions.append("Sleep is below ideal. Aim for 7-8 hours to improve recovery and lower risk.")
    if context["water"] < 2:
        suggestions.append("Hydration is on the lower side. Increase water intake through the day.")
    if context["smoking"] == 1:
        suggestions.append("Smoking strongly increases health risk. Consider a cessation plan.")
    if context["alcohol"] == 1:
        suggestions.append("Reduce alcohol frequency to support better long-term health outcomes.")
    if context["diet"] == "poor":
        suggestions.append("Diet quality is poor. Add more whole foods, vegetables, and balanced meals.")
    if context["activity"] == "low":
        suggestions.append("Physical activity is low. Start with 20-30 minutes of daily movement.")
    if not suggestions and risk == "Low":
        suggestions.append("Most of your habits look good. Keep your routine consistent.")
    if not suggestions:
        suggestions.append("Maintain healthy routines and monitor stress, sleep, and hydration regularly.")
    return suggestions[:4]


@app.route("/")
def index():
    # Serves the single-page frontend that collects user input for prediction.
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # API flow:
    # 1) Receive JSON payload from frontend form submit.
    # 2) Validate required fields and numeric constraints.
    # 3) Build validated context used for suggestions.
    # 4) Run dataset-driven ML prediction through model_pipeline.predict().
    # 5) Return API response shape expected by the existing frontend.
    payload = request.get_json(silent=True) or {}
    validation_error = _validate_payload(payload)
    if validation_error:
        return jsonify({"error": validation_error}), 400

    try:
        context = _prepare_features(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        prediction = predict_health(payload)
    except Exception:
        return jsonify({"error": "Prediction failed due to incompatible input values."}), 400

    response = {
        # Response object returned to frontend for risk card, charts, and suggestions UI.
        "risk": prediction["risk"],
        "confidence": float(prediction["confidence"]),
        "probabilities": prediction["probabilities"],
        "feature_importance": prediction["feature_importance"],
        "weighted_score": float(prediction["weighted_score"]),
        "weighted_explanation": prediction["weighted_explanation"],
        "suggestions": _build_suggestions(prediction["risk"], context),
    }
    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True)
