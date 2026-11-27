"""Train regression models with MLflow tracking and register the champion v1 model."""

from __future__ import annotations
import hashlib
import os
from typing import Any, Dict, Tuple
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import yaml

from canteen.clean import clean_data


def load_params(params_path: str = "params.yaml") -> Dict[str, Any]:
    """Read params.yaml using yaml.safe_load."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_data_sha256(file_path: str) -> str:
    """Compute sha256 hex digest of file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()


def build_pipeline(regressor: Any, numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    """Build an sklearn Pipeline with imputation, OneHotEncoder, and regressor."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])


def train_v1_models(params_path: str = "params.yaml") -> Tuple[str, str, float]:
    """Train candidate models, log to MLflow, and register best run as v1."""
    params = load_params(params_path)
    paths = params["paths"]
    mlflow_cfg = params["mlflow"]
    data_cfg = params["data"]

    train_path = paths["raw_train"]
    later_path = paths["raw_later"]
    model_save_path = paths["model_path"]
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    data_sha = get_data_sha256(train_path)

    # Load and clean training data
    df_train_raw = pd.read_csv(train_path)
    df_train = clean_data(df_train_raw, is_train=True, target_col=data_cfg["target_col"])

    # Load later data (clean)
    df_later = pd.read_csv(later_path)

    feature_cols = data_cfg["numeric_features"] + data_cfg["categorical_features"]
    target_col = data_cfg["target_col"]

    X_train = df_train[feature_cols]
    y_train = df_train[target_col]

    X_later = df_later[feature_cols]
    y_later = df_later[target_col]

    # Setup MLflow
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    candidates = {
        "RandomForest_n100_d10": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=data_cfg["random_state"]),
        "RandomForest_n200_d15": RandomForestRegressor(n_estimators=200, max_depth=15, random_state=data_cfg["random_state"]),
        "GradientBoosting_n100": GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=data_cfg["random_state"]),
        "Ridge_alpha1": Ridge(alpha=1.0, random_state=data_cfg["random_state"]),
    }

    best_run_id = ""
    best_mae = float("inf")
    best_model_name = ""
    best_pipeline = None

    for name, model in candidates.items():
        with mlflow.start_run(run_name=name) as run:
            pipe = build_pipeline(model, data_cfg["numeric_features"], data_cfg["categorical_features"])
            pipe.fit(X_train, y_train)

            preds = pipe.predict(X_later)
            mae = float(mean_absolute_error(y_later, preds))

            # Log parameters
            mlflow.log_param("data_sha256", data_sha)
            mlflow.log_param("model_name", name)
            mlflow.log_param("model_type", type(model).__name__)
            if hasattr(model, "n_estimators"):
                mlflow.log_param("n_estimators", getattr(model, "n_estimators"))
            if hasattr(model, "max_depth"):
                mlflow.log_param("max_depth", getattr(model, "max_depth"))
            if hasattr(model, "alpha"):
                mlflow.log_param("alpha", getattr(model, "alpha"))

            # Log metrics
            mlflow.log_metric("mae_later", mae)

            # Log model
            try:
                mlflow.sklearn.log_model(pipe, artifact_path="model")
            except Exception:
                mlflow.sklearn.log_model(pipe, artifact_path="model", serialization_format="cloudpickle")

            print(f"Run {name} (run_id: {run.info.run_id}): mae_later = {mae:.4f}")

            if mae < best_mae:
                best_mae = mae
                best_run_id = run.info.run_id
                best_model_name = name
                best_pipeline = pipe

    print(f"\nBest Model: {best_model_name} with mae_later: {best_mae:.4f}")
    print(f"best_run_id: {best_run_id}")

    # Register best model in MLflow Model Registry as version 1
    reg_name = mlflow_cfg["registered_model_name"]
    model_uri = f"runs:/{best_run_id}/model"
    model_version = mlflow.register_model(model_uri, reg_name)
    print(f"Registered model '{reg_name}' version: {model_version.version}")

    # Save v1 pipeline to models/model.joblib
    joblib.dump(best_pipeline, model_save_path)
    print(f"Saved champion v1 pipeline to {model_save_path}")

    return best_run_id, reg_name, best_mae


if __name__ == "__main__":
    train_v1_models()
