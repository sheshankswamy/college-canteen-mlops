"""Data cleaning module to fix discovered data problems."""

from __future__ import annotations
import numpy as np
import pandas as pd


def clean_data(
    df: pd.DataFrame,
    is_train: bool = True,
    target_col: str = "plates_sold",
    stuck_start: str = "2026-04-19",
    stuck_end: str = "2026-05-09",
) -> pd.DataFrame:
    """Clean canteen dataset based on discovered problems:
    1. Drop duplicate rows.
    2. Convert Hostel queue_minutes_yesterday from seconds to minutes (factor=60).
    3. Handle stuck sensor on exam_days_left by marking stuck date values as NaN for imputation.
    4. Remove target typo rows (plates_sold > 1000) when target is present.
    5. Clean string whitespace on categorical columns.
    """
    cleaned = df.copy()

    # 1. Deduplicate
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # 2. Fix unit mixup in queue_minutes_yesterday for Hostel
    # If Hostel values are > 60, they were recorded in seconds
    if "queue_minutes_yesterday" in cleaned.columns and "block" in cleaned.columns:
        hostel_mask = (cleaned["block"] == "Hostel") & (cleaned["queue_minutes_yesterday"] > 60)
        cleaned.loc[hostel_mask, "queue_minutes_yesterday"] = (
            cleaned.loc[hostel_mask, "queue_minutes_yesterday"] / 60.0
        )

    # 3. Handle stuck sensor for exam_days_left between start and end dates
    if "date" in cleaned.columns and "exam_days_left" in cleaned.columns:
        stuck_mask = (cleaned["date"] >= stuck_start) & (cleaned["date"] <= stuck_end)
        cleaned.loc[stuck_mask, "exam_days_left"] = np.nan

    # 4. Remove target typos if training data and target column exists
    if is_train and target_col in cleaned.columns:
        cleaned = cleaned[cleaned[target_col] <= 1000].reset_index(drop=True)

    # 5. Clean string columns whitespace
    for col in ["day_type", "block"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    return cleaned
