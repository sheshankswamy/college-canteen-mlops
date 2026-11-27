"""Generate predictions for holdout_features.csv using champion model."""

from __future__ import annotations
import os
import joblib
import pandas as pd
from canteen.train import load_params


def generate_holdout_predictions(params_path: str = "params.yaml") -> pd.DataFrame:
    """Predict plates_sold for holdout_features.csv and save to predictions/holdout_predictions.csv."""
    params = load_params(params_path)
    paths = params["paths"]
    data_cfg = params["data"]

    model_path = paths["model_path"]
    holdout_path = paths["raw_holdout"]
    output_path = paths["predictions_path"]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"Loading champion model from {model_path}...")
    model = joblib.load(model_path)

    print(f"Loading holdout features from {holdout_path}...")
    holdout_df = pd.read_csv(holdout_path)

    feature_cols = data_cfg["numeric_features"] + data_cfg["categorical_features"]
    X_holdout = holdout_df[feature_cols]

    preds = model.predict(X_holdout)

    results = pd.DataFrame({
        "record_id": holdout_df["record_id"],
        "prediction": preds,
    })

    results.to_csv(output_path, index=False)
    print(f"Saved {len(results)} predictions to {output_path}")
    return results


if __name__ == "__main__":
    generate_holdout_predictions()
