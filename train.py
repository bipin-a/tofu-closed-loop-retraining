"""
Trains the job-applicant-fraud model.

Usage:
    python train.py
    python train.py --data data/applications_v2.csv --output candidate_v2.pkl

Outputs a pickle to models/model.pkl. To deploy, manually copy this file
to the prod artifact location and update registry.json by hand.
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA_PATH = Path(__file__).parent / "data" / "applications_v1.csv"
MODEL_PATH = Path(__file__).parent / "models" / "model.pkl"

FEATURES = [
    "application_completion_seconds",
    "hour_of_day",
    "email_domain_risk_score",
    "account_age_days",
    "num_applications_last_24h",
    "ip_location_mismatch_km",
    "is_vpn_or_proxy",
    "profile_trust_score",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=DATA_PATH,
        help="training CSV path (default: data/applications_v1.csv)",
    )
    parser.add_argument(
        "--output",
        default=MODEL_PATH,
        help="model output path (default: models/model.pkl)",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    output_path = Path(args.output)

    df = pd.read_csv(data_path)
    X = df[FEATURES]
    y = df["label"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    preds = model.predict(X)
    accuracy = (preds == y).mean()
    print(f"Accuracy on {data_path}: {accuracy:.4f}")

    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved model to {output_path}")


if __name__ == "__main__":
    main()
