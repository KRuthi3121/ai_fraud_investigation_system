"""Precompute the grounding statistics the LLM investigation assistant needs.

The assistant describes each feature relative to the training data ("higher than
96% of applicants", "this category's fraud rate is 3.8%"). Computing that live
would require shipping the full 48MB training set alongside the model. Instead,
this script distills it once into a small artifact:

  - numeric/binary features: 101 quantiles per column (0th through 100th
    percentile), enough to locate any value to within 1%, which is all the
    generated text needs since it rounds to whole percentages anyway
  - one-hot categorical features: each category's own fraud rate
  - the overall fraud rate, for comparison

Run this after retraining, whenever train.parquet changes.

Usage:
    python scripts/build_grounding_stats.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PARQUET = ROOT / "data" / "processed" / "train.parquet"
MODEL_DIR = ROOT / "models"

CATEGORICAL_COLS = ["payment_type", "employment_status",
                     "housing_status", "source", "device_os"]

QUANTILE_LEVELS = np.linspace(0, 1, 101)


def is_dummy_column(col: str) -> tuple[str | None, str | None]:
    for base in CATEGORICAL_COLS:
        if col.startswith(base + "_"):
            return base, col[len(base) + 1:]
    return None, None


def main() -> None:
    feature_columns = joblib.load(MODEL_DIR / "feature_columns.joblib")

    train_df = pd.read_parquet(TRAIN_PARQUET)
    train_enc = pd.get_dummies(train_df, columns=CATEGORICAL_COLS)
    train_enc = train_enc.reindex(columns=feature_columns, fill_value=0)

    quantiles: dict[str, np.ndarray] = {}
    category_fraud_rates: dict[str, float] = {}

    for col in feature_columns:
        base_col, category_value = is_dummy_column(col)
        if base_col is not None:
            mask = train_df[base_col] == category_value
            category_fraud_rates[col] = float(train_df.loc[mask, "fraud_bool"].mean())
        else:
            quantiles[col] = np.nanquantile(train_enc[col].astype(float), QUANTILE_LEVELS)

    stats = {
        "quantiles": quantiles,
        "category_fraud_rates": category_fraud_rates,
        "overall_fraud_rate": float(train_df["fraud_bool"].mean()),
        "quantile_levels": QUANTILE_LEVELS,
    }

    output_path = MODEL_DIR / "grounding_stats.joblib"
    joblib.dump(stats, output_path)

    size_kb = output_path.stat().st_size / 1024
    print(f"Saved {output_path.relative_to(ROOT)} ({size_kb:.0f} KB)")
    print(f"  {len(quantiles)} numeric features with quantiles")
    print(f"  {len(category_fraud_rates)} categorical features with fraud rates")
    print(f"  overall fraud rate: {stats['overall_fraud_rate']:.2%}")


if __name__ == "__main__":
    main()
