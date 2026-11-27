"""Diagnostic checks to detect the seven data problems in raw canteen data."""

from __future__ import annotations
import argparse
from typing import Any, Dict
import numpy as np
import pandas as pd


def check_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str = "plates_sold",
    threshold: float = 0.98,
) -> Dict[str, Any]:
    """Check for leaking columns missing from holdout or almost perfectly correlated with target."""
    non_target_cols = [c for c in train_df.columns if c != target_col]
    missing_from_holdout = [c for c in non_target_cols if c not in holdout_df.columns]

    leaking_cols = list(missing_from_holdout)
    if target_col in train_df.columns:
        num_cols = train_df.select_dtypes(include=[np.number]).columns
        for c in num_cols:
            if c != target_col:
                corr = abs(train_df[c].corr(train_df[target_col]))
                if corr >= threshold:
                    leaking_cols.append(c)

    if leaking_cols:
        return {"present": True, "column": leaking_cols[0]}
    return {"present": False, "column": None}


def check_unit_mixup(
    train_df: pd.DataFrame,
    group_col: str = "block",
) -> Dict[str, Any]:
    """Check if any group recorded a numeric column in a different unit (e.g., factor of 60, 1000, 12)."""
    numeric_cols = [
        "students_on_campus",
        "menu_price_rs",
        "temp_c",
        "exam_days_left",
        "special_dishes",
        "queue_minutes_yesterday",
    ]
    candidate_factors = [60, 1000, 12, 10, 100]

    for col in numeric_cols:
        if col not in train_df.columns or group_col not in train_df.columns:
            continue
        stats = train_df.groupby(group_col)[col].agg(["median", "mean"]).to_dict("index")
        groups = list(stats.keys())
        for g in groups:
            other_medians = [stats[other]["median"] for other in groups if other != g and stats[other]["median"] > 0]
            if not other_medians:
                continue
            baseline = np.median(other_medians)
            curr = stats[g]["median"]
            if baseline <= 0 or curr <= 0:
                continue

            ratio = curr / baseline
            for f in candidate_factors:
                if 0.85 * f <= ratio <= 1.15 * f:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": g,
                        "factor": f,
                    }
                if 0.85 * (1.0 / f) <= ratio <= 1.15 * (1.0 / f):
                    return {
                        "present": True,
                        "column": col,
                        "group_value": g,
                        "factor": 1.0 / f,
                    }

    return {"present": False, "column": None, "group_value": None, "factor": None}


def check_sentinel_values(train_df: pd.DataFrame) -> Dict[str, Any]:
    """Check for impossible sentinel values like -1, -999, 999, 9999 typed instead of blank."""
    sentinels = [-999, -99, -1, 999, 9999]
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        vc = train_df[col].value_counts()
        for s in sentinels:
            if s in vc.index and vc[s] > 0:
                # If sentinel is a legitimate value (like 0 in special_dishes), skip
                if s == 0 and col in ["exam_days_left", "special_dishes"]:
                    continue
                return {
                    "present": True,
                    "column": col,
                    "value": s,
                    "count": int(vc[s]),
                }

    return {"present": False, "column": None, "value": None, "count": None}


def check_duplicate_rows(train_df: pd.DataFrame) -> Dict[str, Any]:
    """Check for duplicate rows and return extra count."""
    dup_count = int(train_df.duplicated().sum())
    if dup_count > 0:
        return {"present": True, "count": dup_count}
    return {"present": False, "count": None}


def check_stuck_sensor(
    train_df: pd.DataFrame,
    date_col: str = "date",
    min_days: int = 5,
) -> Dict[str, Any]:
    """Sort by date; find any numeric column that shows the same value on every row for a long run of days."""
    df_sorted = train_df.sort_values(date_col).copy()
    numeric_cols = [
        "students_on_campus",
        "menu_price_rs",
        "temp_c",
        "exam_days_left",
        "special_dishes",
        "queue_minutes_yesterday",
    ]

    for col in numeric_cols:
        if col not in df_sorted.columns:
            continue
        s = df_sorted[col]
        run_id = (s != s.shift()).cumsum()
        for _, grp in df_sorted.groupby(run_id):
            unique_dates = grp[date_col].nunique()
            if unique_dates >= min_days:
                return {
                    "present": True,
                    "column": col,
                    "start_date": str(grp[date_col].min()),
                    "end_date": str(grp[date_col].max()),
                }

    return {"present": False, "column": None, "start_date": None, "end_date": None}


def check_target_typos(
    train_df: pd.DataFrame,
    target_col: str = "plates_sold",
    gap_factor: float = 3.0,
) -> Dict[str, Any]:
    """Sort target; find small group far above the rest (e.g. ~10x too big)."""
    if target_col not in train_df.columns:
        return {"present": False, "count": None}

    vals = np.sort(train_df[target_col].dropna().values)
    if len(vals) < 10:
        return {"present": False, "count": None}

    q75 = np.percentile(vals, 75)
    q50 = np.median(vals)
    iqr = q75 - np.percentile(vals, 25)
    cutoff = q75 + 5 * iqr

    # Look for sudden jump
    diffs = np.diff(vals)
    large_gaps = np.where(diffs > 500)[0]

    if len(large_gaps) > 0:
        split_idx = large_gaps[0] + 1
        high_group = vals[split_idx:]
        # Check if high group is roughly 10x median
        if len(high_group) > 0 and np.median(high_group) > gap_factor * q50:
            count = int(np.sum(train_df[target_col] >= vals[split_idx]))
            return {"present": True, "count": count}

    return {"present": False, "count": None}


def check_spelling_variants(
    train_df: pd.DataFrame,
    text_cols: list[str] | None = None,
) -> Dict[str, Any]:
    """Check text columns for messy casing, whitespace, or abbreviations."""
    if text_cols is None:
        text_cols = ["day_type", "block"]

    for col in text_cols:
        if col not in train_df.columns:
            continue
        vals = [str(x) for x in train_df[col].dropna().unique()]
        normalized = {v.strip().lower().replace("-", "").replace(".", "") for v in vals}
        if len(vals) > len(normalized):
            return {
                "present": True,
                "column": col,
                "true_levels": len(normalized),
            }

    return {"present": False, "column": None, "true_levels": None}


def run_all_checks(
    train_path: str = "data/raw/train.csv",
    later_path: str = "data/raw/later.csv",
    holdout_path: str = "data/raw/holdout_features.csv",
) -> Dict[str, Any]:
    """Execute all seven diagnostics and return dictionary."""
    train_df = pd.read_csv(train_path)
    holdout_df = pd.read_csv(holdout_path)

    issues = {
        "leaking_column": check_leaking_column(train_df, holdout_df),
        "unit_mixup": check_unit_mixup(train_df),
        "sentinel_value": check_sentinel_values(train_df),
        "duplicate_rows": check_duplicate_rows(train_df),
        "stuck_sensor": check_stuck_sensor(train_df),
        "target_typos": check_target_typos(train_df),
        "spelling_variants": check_spelling_variants(train_df),
    }
    return issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check raw dataset for seven data issues")
    parser.add_argument("--train", default="data/raw/train.csv", help="Path to train.csv")
    parser.add_argument("--later", default="data/raw/later.csv", help="Path to later.csv")
    parser.add_argument("--holdout", default="data/raw/holdout_features.csv", help="Path to holdout_features.csv")
    args = parser.parse_args()

    results = run_all_checks(args.train, args.later, args.holdout)
    print("=== SEVEN DATA ISSUES SUMMARY ===")
    for k, v in results.items():
        print(f"{k}: {v}")
