from pathlib import Path

import joblib
from fastapi import FastAPI

from src.api.schemas import Application, PredictionResponse
from src.explainability.explainer import explain
from src.llm.investigation import generate_summary
from src.models.predictor import predict as predict_probability

FEATURE_COLUMNS = joblib.load(Path(__file__).resolve().parents[2] / "models" / "feature_columns.joblib")

app = FastAPI(title="AI Fraud Investigation System")


@app.get("/")
def root():
    return {"status": "ok", "service": "AI Fraud Investigation System"}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(application: Application, include_explanation: bool = False):
    raw = application.model_dump()

    if not include_explanation:
        probability = predict_probability(raw)
        return PredictionResponse(fraud_probability=probability)

    explanation = explain(raw)
    summary = generate_summary(explanation, FEATURE_COLUMNS)
    return PredictionResponse(
        fraud_probability=explanation["predicted_probability"],
        top_features=explanation["top_features"],
        summary=summary,
    )
