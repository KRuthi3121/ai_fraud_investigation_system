from pathlib import Path

import anthropic
import pandas as pd
from dotenv import load_dotenv

from src.features.preprocessing import CATEGORICAL_COLS

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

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
_train_df = None
_train_enc = None
_overall_fraud_rate = None


def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def _load_training_context(feature_columns):
    global _train_df, _train_enc, _overall_fraud_rate
    if _train_df is None:
        _train_df = pd.read_parquet(DATA_DIR / "train.parquet")
        _train_enc = pd.get_dummies(_train_df, columns=CATEGORICAL_COLS)
        _train_enc = _train_enc.reindex(columns=feature_columns, fill_value=0)
        _overall_fraud_rate = _train_df["fraud_bool"].mean()
    return _train_df, _train_enc, _overall_fraud_rate


def _is_dummy_column(col):
    for base in CATEGORICAL_COLS:
        if col.startswith(base + "_"):
            return base, col[len(base) + 1:]
    return None, None


def _describe_feature(col, value, feature_columns):
    train_df, train_enc, overall_fraud_rate = _load_training_context(feature_columns)
    base_col, category_value = _is_dummy_column(col)
    if base_col is not None:
        if value:
            mask = train_df[base_col] == category_value
            rate = train_df.loc[mask, "fraud_bool"].mean()
            return f"{base_col} = {category_value} (this category's fraud rate is {rate:.1%}, vs {overall_fraud_rate:.1%} overall)"
        else:
            return f"{base_col} is not {category_value}"
    else:
        pct = (train_enc[col] < value).mean()
        return f"{col} = {value} (higher than {pct:.0%} of applicants in the training data)"


def _format_explanation(explanation: dict, feature_columns: list[str]) -> str:
    lines = [f"Predicted fraud probability: {explanation['predicted_probability']:.2%}", ""]
    lines.append("Top contributing factors (positive pushes toward fraud, negative pushes away):")
    for f in explanation["top_features"]:
        description = _describe_feature(f["feature"], f["value"], feature_columns)
        sign = "+" if f["contribution"] >= 0 else ""
        lines.append(f"- {description}: {sign}{f['contribution']:.3f}")
    return "\n".join(lines)


def generate_summary(explanation: dict, feature_columns: list[str]) -> str:
    """Turn a SHAP explanation into a plain-English investigation summary."""
    shap_text = _format_explanation(explanation, feature_columns)

    client = _get_client()
    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=300,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Application data:\n\n{shap_text}"}],
    )
    return next(block.text for block in response.content if block.type == "text")
