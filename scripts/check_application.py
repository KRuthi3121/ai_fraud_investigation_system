"""Check the live API's prediction for a real application against its true label.

Requires the API to be running (uvicorn src.api.main:app --reload).

Usage:
    python scripts/check_application.py <index>
    python scripts/check_application.py <index> --month-min 0   # check a training-set row instead
"""
import argparse
import json
import urllib.request

import pandas as pd

RAW_CSV = "data/raw/archive/Base.csv"
API_URL = "http://127.0.0.1:8000/predict?include_explanation=true"


def get_application(index: int, month_min: int) -> tuple[dict, int]:
    raw_df = pd.read_csv(RAW_CSV)
    subset = raw_df[raw_df["month"] >= month_min].reset_index(drop=True)
    row = subset.loc[index]

    fields = [c for c in raw_df.columns if c not in ["fraud_bool", "month", "device_fraud_count"]]
    payload = {}
    for col in fields:
        val = row[col]
        if hasattr(val, "item"):
            val = val.item()
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        payload[col] = val

    return payload, int(row["fraud_bool"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, help="Row index within the filtered subset")
    parser.add_argument("--month-min", type=int, default=6,
                         help="Minimum month to filter to before indexing (6 = test set, matches notebooks 05/06)")
    args = parser.parse_args()

    payload, true_label = get_application(args.index, args.month_min)

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())

    print(f"Application index {args.index} (month >= {args.month_min})")
    print(f"True label:             {'FRAUD' if true_label else 'not fraud'}")
    print(f"Predicted probability:  {result['fraud_probability']:.2%}")
    if result.get("summary"):
        print()
        print(result["summary"])


if __name__ == "__main__":
    main()
