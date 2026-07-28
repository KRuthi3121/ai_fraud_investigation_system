import pandas as pd
import numpy as np

CATEGORICAL_COLS = ["payment_type", "employment_status",
                     "housing_status", "source", "device_os"]

SENTINEL_FEATURES = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]


def preprocess(raw_application: dict, feature_columns: list[str]) -> pd.DataFrame:
    """Turn one raw application into a single-row, model-ready DataFrame.

    Applies the same transformations as notebook 02: sentinel (-1) values
    become NaN, intended_balcon_amount's negative values become NaN,
    categoricals are one-hot encoded, and columns are reindexed to match
    exactly what the model was trained on.
    """
    df = pd.DataFrame([raw_application])

    for col in SENTINEL_FEATURES:
        df[col] = df[col].replace(-1, np.nan)

    df.loc[df["intended_balcon_amount"] < 0, "intended_balcon_amount"] = np.nan

    df_enc = pd.get_dummies(df, columns=CATEGORICAL_COLS)
    df_enc = df_enc.reindex(columns=feature_columns, fill_value=0)

    return df_enc
