import shap

from src.features.preprocessing import preprocess
from src.models.predictor import load as load_model

_explainer = None


def get_explainer():
    """Build the SHAP TreeExplainer once, reuse on every call."""
    global _explainer
    if _explainer is None:
        model, _ = load_model()
        _explainer = shap.TreeExplainer(model)
    return _explainer


def explain(raw_application: dict, top_k: int = 10) -> dict:
    """Return the predicted probability and the top_k most influential features
    for one raw application, ranked by absolute SHAP contribution.
    """
    model, feature_columns = load_model()
    row = preprocess(raw_application, feature_columns)

    probability = float(model.predict_proba(row)[0, 1])

    explainer = get_explainer()
    shap_values = explainer(row)
    contributions = shap_values.values[0]
    values = row.iloc[0]

    features = []
    for i, col in enumerate(feature_columns):
        features.append({
            "feature": col,
            "value": values[col],
            "contribution": float(contributions[i]),
        })
    features.sort(key=lambda f: abs(f["contribution"]), reverse=True)

    return {
        "predicted_probability": probability,
        "top_features": features[:top_k],
    }
