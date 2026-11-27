"""FastAPI prediction service for MP095 College Canteen Lunch Rush."""

from __future__ import annotations
from contextlib import asynccontextmanager
import json
import logging
import os
import sys
from typing import Any, Dict, Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects to stdout."""

    def format(self, record: logging.LogRecord) -> str:
        log_obj: Dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            log_obj.update(record.extra_data)
        return json.dumps(log_obj)


# Configure stdout-only JSON logging
logger = logging.getLogger("canteen_api")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(JSONFormatter())
    logger.addHandler(stream_handler)


class PredictRequest(BaseModel):
    students_on_campus: int = Field(..., le=9500, description="Students who entered campus that morning (le 9500)")
    menu_price_rs: float = Field(..., description="Price of the main thali in rupees")
    temp_c: float = Field(..., ge=5, description="Temperature at noon in deg C (ge 5)")
    exam_days_left: float = Field(..., description="Days left to the next exam")
    special_dishes: int = Field(..., description="Special dishes on the menu")
    queue_minutes_yesterday: float = Field(..., description="Average queue time the day before in minutes")
    day_type: Literal["weekday", "saturday", "holiday"]
    block: Literal["A-Block", "B-Block", "Hostel"]


class PredictResponse(BaseModel):
    prediction: float


class HealthResponse(BaseModel):
    status: str = "ok"


model_pipeline = None


def load_model(model_path: str = "models/model.joblib"):
    """Load model pipeline from disk."""
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_pipeline
    model_pipeline = load_model()
    logger.info("Application startup: champion model loaded", extra={"extra_data": {"model_loaded": model_pipeline is not None}})
    yield
    logger.info("Application shutdown", extra={"extra_data": {}})


app = FastAPI(
    title="College Canteen Lunch Rush Prediction API",
    description="Predict plates_sold for Bhopal Institute Canteen",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Predict plates_sold given the 8 input features."""
    global model_pipeline
    if model_pipeline is None:
        model_pipeline = load_model()
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Model artifact not found.")

    features = {
        "students_on_campus": [payload.students_on_campus],
        "menu_price_rs": [payload.menu_price_rs],
        "temp_c": [payload.temp_c],
        "exam_days_left": [payload.exam_days_left],
        "special_dishes": [payload.special_dishes],
        "queue_minutes_yesterday": [payload.queue_minutes_yesterday],
        "day_type": [payload.day_type],
        "block": [payload.block],
    }
    input_df = pd.DataFrame(features)

    try:
        pred_value = float(model_pipeline.predict(input_df)[0])
    except Exception as e:
        logger.error(f"Inference error: {str(e)}", extra={"extra_data": {"error": str(e)}})
        raise HTTPException(status_code=500, detail="Inference failure")

    # Structured JSON log per prediction to stdout
    log_record = {
        "event": "prediction_served",
        "day_type": payload.day_type,
        "block": payload.block,
        "prediction": round(pred_value, 2),
    }
    logger.info("Prediction generated", extra={"extra_data": log_record})

    return PredictResponse(prediction=pred_value)
