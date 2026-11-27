"""Drift monitoring, group MAE analysis, retraining v2, and champion promotion."""

from __future__ import annotations
import hashlib
import os
from typing import Any, Dict
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge
import yaml

from canteen.clean import clean_data
from canteen.train import build_pipeline, get_data_sha256, load_params


def compute_psi(reference: np.ndarray, current: np.ndarray, num_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using bin edges from reference."""
    ref = reference[~np.isnan(reference)]
    curr = current[~np.isnan(current)]

    if len(ref) == 0 or len(curr) == 0:
        return 0.0

    edges = np.linspace(np.min(ref), np.max(ref), num_bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    curr_counts, _ = np.histogram(curr, bins=edges)

    # Use small epsilon for 0 counts to prevent div-by-zero
    ref_props = np.where(ref_counts == 0, 1e-4, ref_counts) / len(ref)
    curr_props = np.where(curr_counts == 0, 1e-4, curr_counts) / len(curr)

    ref_props /= np.sum(ref_props)
    curr_props /= np.sum(curr_props)

    psi_val = np.sum((ref_props - curr_props) * np.log(ref_props / curr_props))
    return float(psi_val)


def run_monitoring_and_retraining(params_path: str = "params.yaml") -> Dict[str, Any]:
    """Execute monitoring, calculate PSI, group MAE, retrain v2, check promotion rule, update findings.yaml."""
    params = load_params(params_path)
    paths = params["paths"]
    mlflow_cfg = params["mlflow"]
    data_cfg = params["data"]

    # 1. Load data
    raw_train = pd.read_csv(paths["raw_train"])
    train_clean = clean_data(raw_train, is_train=True, target_col=data_cfg["target_col"])
    later_df = pd.read_csv(paths["raw_later"])

    feature_cols = data_cfg["numeric_features"] + data_cfg["categorical_features"]
    target_col = data_cfg["target_col"]

    # 2. Compute PSI for each numeric column
    psi_dict: Dict[str, float] = {}
    for col in data_cfg["numeric_features"]:
        val = compute_psi(train_clean[col].values, later_df[col].values, num_bins=10)
        psi_dict[col] = round(val, 6)

    most_drifted = max(psi_dict, key=psi_dict.get)
    print(f"PSI values: {psi_dict}")
    print(f"Most drifted feature: {most_drifted}")

    # 3. Load v1 model and compute MAE on later.csv overall & per block
    v1_model = joblib.load(paths["model_path"])
    later_preds_v1 = v1_model.predict(later_df[feature_cols])
    later_df_copy = later_df.copy()
    later_df_copy["pred_v1"] = later_preds_v1

    mae_by_group: Dict[str, float] = {}
    for block_name in ["A-Block", "B-Block", "Hostel"]:
        sub = later_df_copy[later_df_copy["block"] == block_name]
        b_mae = float(mean_absolute_error(sub[target_col], sub["pred_v1"]))
        mae_by_group[block_name] = round(b_mae, 4)

    worst_group = max(mae_by_group, key=mae_by_group.get)
    print(f"MAE by group: {mae_by_group}")
    print(f"Worst served group: {worst_group}")

    # 4. Sort later.csv by date, split 70% / 30%
    later_sorted = later_df.sort_values("date").reset_index(drop=True)
    n_total = len(later_sorted)
    n_split = int(0.70 * n_total)
    later_first70 = later_sorted.iloc[:n_split].copy()
    later_last30 = later_sorted.iloc[n_split:].copy()

    # Compute v1 MAE on last 30% check set
    v1_check_preds = v1_model.predict(later_last30[feature_cols])
    mae_v1_on_check = float(mean_absolute_error(later_last30[target_col], v1_check_preds))
    print(f"mae_v1_on_check: {mae_v1_on_check:.4f}")

    # 5. Retrain v2 on cleaned train + first 70% of later
    combined_train = pd.concat(
        [train_clean[feature_cols + [target_col]], later_first70[feature_cols + [target_col]]],
        ignore_index=True,
    )

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])
    data_sha = get_data_sha256(paths["raw_train"])

    with mlflow.start_run(run_name="retrain_v2_ridge") as run:
        pipe_v2 = build_pipeline(
            Ridge(alpha=1.0, random_state=data_cfg["random_state"]),
            data_cfg["numeric_features"],
            data_cfg["categorical_features"],
        )
        pipe_v2.fit(combined_train[feature_cols], combined_train[target_col])

        v2_check_preds = pipe_v2.predict(later_last30[feature_cols])
        mae_v2_on_check = float(mean_absolute_error(later_last30[target_col], v2_check_preds))

        # Log params & metrics
        mlflow.log_param("data_sha256", data_sha)
        mlflow.log_param("model_name", "retrain_v2_ridge")
        mlflow.log_param("train_samples", len(combined_train))
        mlflow.log_metric("mae_v1_on_check", mae_v1_on_check)
        mlflow.log_metric("mae_v2_on_check", mae_v2_on_check)
        mlflow.log_metric("mae_later", mae_v2_on_check)

        try:
            mlflow.sklearn.log_model(pipe_v2, artifact_path="model")
        except Exception:
            mlflow.sklearn.log_model(pipe_v2, artifact_path="model", serialization_format="cloudpickle")

        v2_run_id = run.info.run_id

    print(f"mae_v2_on_check: {mae_v2_on_check:.4f}")

    # Register v2 in Model Registry
    reg_name = mlflow_cfg["registered_model_name"]
    model_uri = f"runs:/{v2_run_id}/model"
    v2_version_info = mlflow.register_model(model_uri, reg_name)
    v2_version = str(v2_version_info.version)
    print(f"Registered version {v2_version} for model {reg_name}")

    # 6. Apply promotion rule: promote v2 only if v2 <= 0.92 * v1
    client = MlflowClient()
    if mae_v2_on_check <= 0.92 * mae_v1_on_check:
        decision = "promote"
        champion_version = int(v2_version)
        client.set_registered_model_alias(reg_name, "champion", v2_version)
        joblib.dump(pipe_v2, paths["model_path"])
        print(f"Decision: PROMOTE. v2 is alias @champion. Saved to {paths['model_path']}")
    else:
        decision = "keep"
        champion_version = 1
        client.set_registered_model_alias(reg_name, "champion", "1")
        print("Decision: KEEP. v1 remains champion.")

    # 7. Update reports/findings.yaml
    findings_path = paths["findings_path"]
    with open(findings_path, "r", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    findings["tracking"]["champion_version"] = champion_version
    findings["monitoring"] = {
        "psi": psi_dict,
        "most_drifted_feature": most_drifted,
        "mae_by_group": {
            "A-Block": round(mae_by_group["A-Block"], 4),
            "B-Block": round(mae_by_group["B-Block"], 4),
            "Hostel": round(mae_by_group["Hostel"], 4),
        },
        "worst_served_group": worst_group,
        "mae_v1_on_check": round(mae_v1_on_check, 4),
        "mae_v2_on_check": round(mae_v2_on_check, 4),
        "decision": decision,
    }

    # Custom yaml dump to preserve format and comments if possible or format cleanly
    # Let's write findings cleanly
    with open(findings_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    print(f"Updated {findings_path} successfully.")
    return findings


if __name__ == "__main__":
    run_monitoring_and_retraining()
