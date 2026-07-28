from pathlib import Path

import joblib

from src.features.preprocessing import preprocess

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"

_model = None
_feature_columns = None


def load():
    """Load the trained model and its feature schema once, reuse on every call."""
    global _model, _feature_columns
    if _model is None:
        _model = joblib.load(MODEL_DIR / "xgboost_tuned.joblib")
        _feature_columns = joblib.load(MODEL_DIR / "feature_columns.joblib")
    return _model, _feature_columns


def predict(raw_application: dict) -> float:
    """Return the fraud probability for one raw application."""
    model, feature_columns = load()
    row = preprocess(raw_application, feature_columns)
    return float(model.predict_proba(row)[0, 1])
