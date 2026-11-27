"""Comprehensive test suite for Canteen Rush prediction service and data pipeline."""

from __future__ import annotations
import os
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from app.main import app, load_model
from canteen.clean import clean_data


@pytest.fixture(scope="session", autouse=True)
def ensure_dummy_model():
    """Ensure a model pipeline exists for testing if models/model.joblib is missing."""
    os.makedirs("models", exist_ok=True)
    model_file = "models/model.joblib"
    created_dummy = False
    if not os.path.exists(model_file):
        # Create a tiny dummy pipeline that predicts a constant
        dummy = Pipeline([("regressor", DummyRegressor(strategy="constant", constant=350.0))])
        # Fit on 1 dummy row
        X = pd.DataFrame({
            "students_on_campus": [3000],
            "menu_price_rs": [70.0],
            "temp_c": [25.0],
            "exam_days_left": [10.0],
            "special_dishes": [2],
            "queue_minutes_yesterday": [20.0],
            "day_type": ["weekday"],
            "block": ["A-Block"],
        })
        dummy.fit(X, [350.0])
        joblib.dump(dummy, model_file)
        created_dummy = True

    yield

    if created_dummy and os.path.exists(model_file):
        try:
            os.remove(model_file)
        except OSError:
            pass


@pytest.fixture
def client():
    with TestClient(app) as tc:
        yield tc


def test_health_check(client: TestClient):
    """Test GET /health returns status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid(client: TestClient):
    """Test valid POST /predict payload returns numeric prediction."""
    payload = {
        "students_on_campus": 4000,
        "menu_price_rs": 75.0,
        "temp_c": 28.0,
        "exam_days_left": 14.0,
        "special_dishes": 3,
        "queue_minutes_yesterday": 20.5,
        "day_type": "weekday",
        "block": "A-Block",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))


def test_predict_reject_students_over_9500(client: TestClient):
    """Test client rule: students_on_campus > 9500 is rejected with 422."""
    payload = {
        "students_on_campus": 9501,
        "menu_price_rs": 75.0,
        "temp_c": 28.0,
        "exam_days_left": 14.0,
        "special_dishes": 3,
        "queue_minutes_yesterday": 20.5,
        "day_type": "weekday",
        "block": "Hostel",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_reject_temp_below_5(client: TestClient):
    """Test client rule: temp_c < 5 is rejected with 422."""
    payload = {
        "students_on_campus": 3000,
        "menu_price_rs": 75.0,
        "temp_c": 4.0,
        "exam_days_left": 14.0,
        "special_dishes": 3,
        "queue_minutes_yesterday": 20.5,
        "day_type": "holiday",
        "block": "B-Block",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_cleaning_deduplication():
    """Test clean_data properly drops duplicate rows on an in-memory DataFrame."""
    df_raw = pd.DataFrame({
        "record_id": ["R1", "R1", "R2"],
        "date": ["2026-01-01", "2026-01-01", "2026-01-02"],
        "students_on_campus": [1000, 1000, 2000],
        "menu_price_rs": [50.0, 50.0, 60.0],
        "temp_c": [20.0, 20.0, 22.0],
        "exam_days_left": [10.0, 10.0, 5.0],
        "special_dishes": [1, 1, 2],
        "queue_minutes_yesterday": [15.0, 15.0, 25.0],
        "day_type": ["weekday", "weekday", "saturday"],
        "block": ["A-Block", "A-Block", "Hostel"],
        "plates_sold": [300, 300, 400],
    })
    df_clean = clean_data(df_raw, is_train=True)
    assert len(df_clean) == 2
    assert df_clean["record_id"].tolist() == ["R1", "R2"]


def test_cleaning_unit_mixup():
    """Test clean_data divides Hostel queue_minutes_yesterday (>60s) by 60."""
    df_raw = pd.DataFrame({
        "record_id": ["R1", "R2"],
        "date": ["2026-01-01", "2026-01-01"],
        "students_on_campus": [1000, 1500],
        "menu_price_rs": [50.0, 50.0],
        "temp_c": [20.0, 20.0],
        "exam_days_left": [10.0, 10.0],
        "special_dishes": [1, 1],
        "queue_minutes_yesterday": [1200.0, 20.0],
        "day_type": ["weekday", "weekday"],
        "block": ["Hostel", "A-Block"],
        "plates_sold": [300, 350],
    })
    df_clean = clean_data(df_raw, is_train=True)
    assert df_clean.loc[df_clean["block"] == "Hostel", "queue_minutes_yesterday"].iloc[0] == 20.0
    assert df_clean.loc[df_clean["block"] == "A-Block", "queue_minutes_yesterday"].iloc[0] == 20.0


def test_cleaning_target_typos():
    """Test clean_data removes rows where plates_sold > 1000."""
    df_raw = pd.DataFrame({
        "record_id": ["R1", "R2", "R3"],
        "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "students_on_campus": [1000, 1500, 2000],
        "menu_price_rs": [50.0, 50.0, 50.0],
        "temp_c": [20.0, 20.0, 20.0],
        "exam_days_left": [10.0, 10.0, 10.0],
        "special_dishes": [1, 1, 1],
        "queue_minutes_yesterday": [20.0, 20.0, 20.0],
        "day_type": ["weekday", "weekday", "weekday"],
        "block": ["Hostel", "Hostel", "Hostel"],
        "plates_sold": [300, 3500, 450],
    })
    df_clean = clean_data(df_raw, is_train=True)
    assert len(df_clean) == 2
    assert 3500 not in df_clean["plates_sold"].values


def test_cleaning_stuck_sensor():
    """Test clean_data sets exam_days_left to NaN during stuck dates."""
    df_raw = pd.DataFrame({
        "record_id": ["R1", "R2", "R3"],
        "date": ["2026-04-18", "2026-04-25", "2026-05-10"],
        "students_on_campus": [1000, 1500, 2000],
        "menu_price_rs": [50.0, 50.0, 50.0],
        "temp_c": [20.0, 20.0, 20.0],
        "exam_days_left": [45.0, 51.0, 30.0],
        "special_dishes": [1, 1, 1],
        "queue_minutes_yesterday": [20.0, 20.0, 20.0],
        "day_type": ["weekday", "weekday", "weekday"],
        "block": ["A-Block", "A-Block", "A-Block"],
        "plates_sold": [300, 350, 400],
    })
    df_clean = clean_data(df_raw, is_train=True, stuck_start="2026-04-19", stuck_end="2026-05-09")
    assert not np.isnan(df_clean.loc[df_clean["record_id"] == "R1", "exam_days_left"].iloc[0])
    assert np.isnan(df_clean.loc[df_clean["record_id"] == "R2", "exam_days_left"].iloc[0])
    assert not np.isnan(df_clean.loc[df_clean["record_id"] == "R3", "exam_days_left"].iloc[0])

