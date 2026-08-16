import os
from pathlib import Path

import anthropic
import joblib
import numpy as np
from dotenv import load_dotenv

from src.features.preprocessing import CATEGORICAL_COLS

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"

load_dotenv()

SYSTEM_PROMPT = """You are a fraud investigation assistant. You write short, factual summaries \
explaining why a machine learning model flagged a financial application, based only on the \
SHAP feature contribution data provided.

Rules:
- Base your summary only on the data given. Do not invent details not present in the input.
- Feature values are already described relative to other applicants (a percentile, or a category's \
fraud rate). Use that framing to judge whether something is unusual. Do not independently judge \
whether a raw number is high or low, and never assume a unit like dollars unless it is stated.
- Write 3-5 sentences in plain English for a human fraud analyst, not a data scientist.
- Group related factors together where it reads naturally, rather than listing every feature mechanically.
- If the evidence is mixed (some factors point toward fraud, some against), say so explicitly.
- Do not use technical jargon like "SHAP value", "log-odds", or "percentile" in the summary itself."""

_client = None
_stats = None


def _get_client():
    global _client
    if _client is None:
        # Strip whitespace defensively: python-dotenv trims stray spaces
        # around "KEY= value" automatically, but not every way of setting an
        # env var does (e.g. `docker run --env-file`), and a leading space
        # turns into an invalid HTTP header value that fails with a
        # confusing connection error rather than an auth error.
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


def _load_stats():
    """Load the precomputed grounding statistics (see scripts/build_grounding_stats.py).

    Serving never touches the training data: everything needed to describe a
    feature relative to the training distribution lives in this small artifact.
    """
    global _stats
    if _stats is None:
        _stats = joblib.load(MODEL_DIR / "grounding_stats.joblib")
    return _stats


def _is_dummy_column(col):
    for base in CATEGORICAL_COLS:
        if col.startswith(base + "_"):
            return base, col[len(base) + 1:]
    return None, None


def _describe_feature(col, value):
    stats = _load_stats()

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return f"{col} = not provided for this application"

    base_col, category_value = _is_dummy_column(col)
    if base_col is not None:
        if value:
            rate = stats["category_fraud_rates"][col]
            overall = stats["overall_fraud_rate"]
            return (f"{base_col} = {category_value} (this category's fraud rate is "
                    f"{rate:.1%}, vs {overall:.1%} overall)")
        return f"{base_col} is not {category_value}"

    quantiles = stats["quantiles"][col]
    # Cap at 99%: a value at the very top of the distribution is not "higher
    # than 100% of applicants", which reads as nonsense in the generated text.
    pct = min(np.searchsorted(quantiles, value) / (len(quantiles) - 1), 0.99)
    return f"{col} = {value} (higher than {pct:.0%} of applicants in the training data)"


def _format_explanation(explanation: dict) -> str:
    lines = [f"Predicted fraud probability: {explanation['predicted_probability']:.2%}", ""]
    lines.append("Top contributing factors (positive pushes toward fraud, negative pushes away):")
    for f in explanation["top_features"]:
        description = _describe_feature(f["feature"], f["value"])
        sign = "+" if f["contribution"] >= 0 else ""
        lines.append(f"- {description}: {sign}{f['contribution']:.3f}")
    return "\n".join(lines)


def generate_summary(explanation: dict) -> str:
    """Turn a SHAP explanation into a plain-English investigation summary."""
    shap_text = _format_explanation(explanation)

    client = _get_client()
    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=300,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Application data:\n\n{shap_text}"}],
    )
    return next(block.text for block in response.content if block.type == "text")
