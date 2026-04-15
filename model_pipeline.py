# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATASET_PATH = Path(__file__).resolve().parent / "dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"

RISK_LEVELS = ["Low", "Medium", "High"]
WEIGHTS = {
    "sleep": 0.25,
    "age": 0.15,
    "bmi": 0.10,
    "stress": 0.20,
    "activity": 0.10,
    "alcohol": 0.10,
    "diet": 0.10,
}

GENDER_MAP = {"male": 0, "female": 1, "other": 2}
ACTIVITY_MAP = {"low": 0, "medium": 1, "high": 2}
BMI_MAP = {"underweight": 0, "normal": 1, "normal weight": 1, "overweight": 2, "obese": 3}

FEATURE_ORDER = [
    "age",
    "sleep_duration",
    "stress_level",
    "activity_level",
    "bmi_category",
    "gender",
    "heart_rate",
    "daily_steps",
    "systolic",
    "diastolic",
]


def _normalize_text(value) -> str:
    return str(value).strip().lower()


def _activity_to_bucket(value) -> int:
    if isinstance(value, str):
        return ACTIVITY_MAP.get(_normalize_text(value), 1)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 1
    if numeric <= 35:
        return 0
    if numeric <= 60:
        return 1
    return 2


def _bmi_category_from_payload(payload: Dict) -> str:
    explicit = payload.get("bmi_category")
    if explicit:
        return _normalize_text(explicit)
    try:
        height = float(payload.get("height", 0))
        weight = float(payload.get("weight", 0))
    except (TypeError, ValueError):
        return "normal"
    if height <= 0 or weight <= 0:
        return "normal"
    bmi = weight / ((height / 100) ** 2)
    if bmi < 18.5:
        return "underweight"
    if bmi < 25:
        return "normal"
    if bmi < 30:
        return "overweight"
    return "obese"


def load_data() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATASET_PATH}")
    return pd.read_csv(DATASET_PATH).dropna().copy()


def preprocess_data(dataset: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    cols = {col.lower().strip(): col for col in dataset.columns}
    required = [
        "gender",
        "age",
        "sleep duration",
        "physical activity level",
        "stress level",
        "bmi category",
        "heart rate",
        "daily steps",
        "systolic",
        "diastolic",
        "sleep disorder",
    ]
    missing_cols = [name for name in required if name not in cols]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    x = pd.DataFrame(
        {
            "age": pd.to_numeric(dataset[cols["age"]], errors="coerce"),
            "sleep_duration": pd.to_numeric(dataset[cols["sleep duration"]], errors="coerce"),
            "stress_level": pd.to_numeric(dataset[cols["stress level"]], errors="coerce"),
            "activity_level": dataset[cols["physical activity level"]].apply(_activity_to_bucket),
            "bmi_category": dataset[cols["bmi category"]].map(
                lambda value: BMI_MAP.get(_normalize_text(value), 1)
            ),
            "gender": dataset[cols["gender"]].map(
                lambda value: GENDER_MAP.get(_normalize_text(value), 2)
            ),
            "heart_rate": pd.to_numeric(dataset[cols["heart rate"]], errors="coerce"),
            "daily_steps": pd.to_numeric(dataset[cols["daily steps"]], errors="coerce"),
            "systolic": pd.to_numeric(dataset[cols["systolic"]], errors="coerce"),
            "diastolic": pd.to_numeric(dataset[cols["diastolic"]], errors="coerce"),
        }
    ).dropna()

    y_raw = dataset.loc[x.index, cols["sleep disorder"]].astype(str).str.strip()
    y_cat = y_raw.astype("category")
    y = pd.Series(y_cat.cat.codes, index=x.index, name="target")
    code_to_label = dict(enumerate(y_cat.cat.categories.tolist()))

    label_to_risk = {}
    for label in code_to_label.values():
        lower = _normalize_text(label)
        if "unknown" in lower or "none" in lower:
            label_to_risk[label] = "Low"
        elif "apnea" in lower:
            label_to_risk[label] = "High"
        else:
            label_to_risk[label] = "Medium"

    metadata = {
        "feature_order": FEATURE_ORDER,
        "code_to_label": code_to_label,
        "label_to_risk": label_to_risk,
        "median_defaults": x.median(numeric_only=True).to_dict(),
    }
    return x[FEATURE_ORDER], y, metadata


def _rf_grid_search(x_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    param_grid = {
        "n_estimators": [200, 500, 800],
        "max_depth": [5, 10, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    }
    grid = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        scoring="accuracy",
        cv=5,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(x_train, y_train)
    return grid.best_estimator_


def _extract_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        scores = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        scores = np.abs(coef).mean(axis=0)
    else:
        scores = np.ones(len(feature_names), dtype=float)
    scores = scores / (scores.sum() + 1e-12)
    return dict(zip(feature_names, scores.tolist()))


def _select_important_features(model: RandomForestClassifier, feature_names, threshold: float = 0.02):
    imp = _extract_feature_importance(model, feature_names)
    selected = [name for name in feature_names if imp.get(name, 0.0) >= threshold]
    return selected or list(feature_names)


def _candidate_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            random_state=42,
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "LogisticRegression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000, random_state=42))]
        ),
    }


def _evaluate_and_choose_model(x_train: pd.DataFrame, y_train: pd.Series):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name = ""
    best_score = -1.0
    best_model = None
    cv_stats = {}

    for name, model in _candidate_models().items():
        scores = cross_val_score(model, x_train, y_train, cv=skf, scoring="accuracy", n_jobs=-1)
        mean_acc = float(scores.mean())
        std_acc = float(scores.std())
        cv_stats[name] = {"mean_accuracy": mean_acc, "std_accuracy": std_acc}
        print(f"[CV] {name}: mean={mean_acc:.4f}, std={std_acc:.4f}")
        if mean_acc > best_score:
            best_score = mean_acc
            best_name = name
            best_model = clone(model)

    best_model.fit(x_train, y_train)
    return best_name, best_model, cv_stats


def train_model() -> Dict:
    dataset = load_data()
    x, y, metadata = preprocess_data(dataset)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    tuned_rf = _rf_grid_search(x_train, y_train)
    selected_features = _select_important_features(tuned_rf, x_train.columns, threshold=0.02)
    print(f"[Feature Selection] Using {len(selected_features)} features: {selected_features}")

    x_train_sel = x_train[selected_features]
    x_test_sel = x_test[selected_features]

    best_name, best_model, cv_stats = _evaluate_and_choose_model(x_train_sel, y_train)

    y_pred = best_model.predict(x_test_sel)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    conf = confusion_matrix(y_test, y_pred)
    cls_report = classification_report(y_test, y_pred, zero_division=0)

    print(f"[Best Model] {best_name}")
    print(f"[Test] Accuracy={acc:.4f}")
    print(f"[Test] Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")
    print("[Test] Confusion Matrix:")
    print(conf)
    print("[Test] Classification Report:")
    print(cls_report)

    median_defaults = x[selected_features].median(numeric_only=True).to_dict()
    return {
        "model": best_model,
        "model_name": best_name,
        "feature_order": metadata["feature_order"],
        "selected_features": selected_features,
        "code_to_label": metadata["code_to_label"],
        "label_to_risk": metadata["label_to_risk"],
        "median_defaults": median_defaults,
        "metrics": {
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "cv": cv_stats,
        },
    }


def _load_or_train_artifact() -> Dict:
    if MODEL_PATH.exists():
        artifact = joblib.load(MODEL_PATH)
        required_keys = {
            "model",
            "model_name",
            "selected_features",
            "code_to_label",
            "label_to_risk",
            "median_defaults",
        }
        if required_keys.issubset(set(artifact.keys())):
            return artifact
    artifact = train_model()
    joblib.dump(artifact, MODEL_PATH)
    return artifact


MODEL_ARTIFACT = _load_or_train_artifact()


def _to_model_input(input_data: Dict) -> pd.DataFrame:
    defaults = MODEL_ARTIFACT["median_defaults"]

    def _num(key: str, fallback_key: str) -> float:
        value = input_data.get(key, defaults.get(fallback_key, 0.0))
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(defaults.get(fallback_key, 0.0))

    row = {
        "age": _num("age", "age"),
        "sleep_duration": _num("sleep", "sleep_duration"),
        "stress_level": _num("stress", "stress_level"),
        "activity_level": _activity_to_bucket(input_data.get("activity", "medium")),
        "bmi_category": BMI_MAP.get(_bmi_category_from_payload(input_data), defaults.get("bmi_category", 1.0)),
        "gender": GENDER_MAP.get(_normalize_text(input_data.get("gender", "other")), defaults.get("gender", 2.0)),
        "heart_rate": _num("heart_rate", "heart_rate"),
        "daily_steps": _num("daily_steps", "daily_steps"),
        "systolic": _num("systolic", "systolic"),
        "diastolic": _num("diastolic", "diastolic"),
    }
    selected_features = MODEL_ARTIFACT["selected_features"]
    ordered = [row.get(name, defaults.get(name, 0.0)) for name in selected_features]
    return pd.DataFrame([ordered], columns=selected_features)


def _risk_probabilities(class_probs: np.ndarray, classes: np.ndarray) -> Dict[str, float]:
    code_to_label = MODEL_ARTIFACT["code_to_label"]
    label_to_risk = MODEL_ARTIFACT["label_to_risk"]
    totals = {"Low": 0.0, "Medium": 0.0, "High": 0.0}
    for class_code, prob in zip(classes.tolist(), class_probs.tolist()):
        label = code_to_label.get(int(class_code), "")
        totals[label_to_risk.get(label, "Medium")] += float(prob)
    vec = np.array([totals["Low"], totals["Medium"], totals["High"]], dtype=float)
    vec = np.clip(vec, 1e-9, None)
    vec = vec / vec.sum()
    return {"low": float(vec[0]), "medium": float(vec[1]), "high": float(vec[2])}


def _feature_importance() -> Dict[str, float]:
    model = MODEL_ARTIFACT["model"]
    selected_features = MODEL_ARTIFACT["selected_features"]
    estimator = model.named_steps["model"] if isinstance(model, Pipeline) else model
    by_feature = _extract_feature_importance(estimator, selected_features)
    mapped = {
        "stress": by_feature.get("stress_level", 0.0),
        "activity": by_feature.get("activity_level", 0.0),
        "diet": 0.0,
        "sleep": by_feature.get("sleep_duration", 0.0),
        "bmi": by_feature.get("bmi_category", 0.0),
        "water": 0.0,
        "age": by_feature.get("age", 0.0),
        "smoking": 0.0,
        "alcohol": 0.0,
    }
    total = sum(mapped.values()) + 1e-12
    return {k: float(v / total) for k, v in mapped.items()}


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _diet_risk_score(value) -> float:
    return {"poor": 1.0, "moderate": 0.5, "good": 0.0}.get(_normalize_text(value), 0.5)


def _activity_risk_score(value) -> float:
    mapping = {"low": 1.0, "medium": 0.5, "high": 0.0}
    if isinstance(value, str):
        return mapping.get(_normalize_text(value), 0.5)
    return {0: 1.0, 1: 0.5, 2: 0.0}.get(_activity_to_bucket(value), 0.5)


def _weighted_inputs(payload: Dict) -> Dict[str, float]:
    def _safe_num(key: str, default: float = 0.0) -> float:
        try:
            return float(payload.get(key, default))
        except (TypeError, ValueError):
            return float(default)

    age = _safe_num("age", 35.0)
    sleep = _safe_num("sleep", 7.0)
    stress = _safe_num("stress", 5.0)
    alcohol = 1.0 if bool(payload.get("alcohol", False)) else 0.0
    try:
        height = float(payload.get("height", 0.0))
        weight = float(payload.get("weight", 0.0))
    except (TypeError, ValueError):
        height, weight = 0.0, 0.0
    bmi = weight / ((height / 100) ** 2) if (height > 0 and weight > 0) else 24.0

    return {
        "sleep": _clip01(abs(sleep - 8.0) / 8.0),
        "age": _clip01(age / 100.0),
        "bmi": _clip01((bmi - 18.5) / (35.0 - 18.5)),
        "stress": _clip01(stress / 10.0),
        "activity": _activity_risk_score(payload.get("activity", "medium")),
        "alcohol": _clip01(alcohol),
        "diet": _diet_risk_score(payload.get("diet", "moderate")),
    }


def _calculate_weighted_score(payload: Dict):
    normalized = _weighted_inputs(payload)
    contributions = {name: normalized.get(name, 0.5) * weight for name, weight in WEIGHTS.items()}
    weighted_score = float(sum(contributions.values()))
    top = sorted(contributions.items(), key=lambda item: item[1], reverse=True)[:2]
    phrase_map = {
        "sleep": "poor sleep pattern",
        "age": "age profile",
        "bmi": "BMI range",
        "stress": "high stress",
        "activity": "low activity",
        "alcohol": "alcohol use",
        "diet": "diet quality",
    }
    explanation_bits = [phrase_map.get(name, name) for name, score in top if score > 0.01]
    explanation = (
        " and ".join(explanation_bits).capitalize() + " increased your risk."
        if explanation_bits
        else "Weighted lifestyle factors are balanced."
    )
    return weighted_score, contributions, explanation


def _weighted_distribution(weighted_score: float) -> np.ndarray:
    low = _clip01(1.0 - (weighted_score * 1.3))
    high = _clip01((weighted_score - 0.35) / 0.65)
    medium = _clip01(1.0 - abs(weighted_score - 0.5) * 2.0)
    vec = np.array([low, medium, high], dtype=float)
    vec = np.clip(vec, 1e-9, None)
    return vec / vec.sum()


def predict(input_data: Dict) -> Dict:
    x_input = _to_model_input(input_data)
    model = MODEL_ARTIFACT["model"]
    probs = model.predict_proba(x_input)[0]
    classes = model.classes_
    risk_probs = _risk_probabilities(probs, classes)
    ml_vector = np.array([risk_probs["low"], risk_probs["medium"], risk_probs["high"]], dtype=float)

    weighted_score, weighted_contributions, weighted_explanation = _calculate_weighted_score(input_data)
    weighted_vec = _weighted_distribution(weighted_score)
    risk_vector = (0.75 * ml_vector) + (0.25 * weighted_vec)
    risk_vector = np.clip(risk_vector, 1e-9, None)
    risk_vector = risk_vector / risk_vector.sum()

    top_idx = int(risk_vector.argmax())
    return {
        "risk": RISK_LEVELS[top_idx],
        "confidence": float(risk_vector[top_idx]),
        "probabilities": {
            "low": float(risk_vector[0]),
            "medium": float(risk_vector[1]),
            "high": float(risk_vector[2]),
        },
        "feature_importance": _feature_importance(),
        "weighted_score": weighted_score,
        "weighted_explanation": weighted_explanation,
        "weighted_contributions": {k: float(v) for k, v in weighted_contributions.items()},
    }
