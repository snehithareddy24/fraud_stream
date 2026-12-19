"""Dataset loading, cleaning and time aware splitting.

Implements PRD machine_learning_pipeline.step_2_preprocessing and step_3_split.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import (
    PCA_FEATURES,
    RAW_REQUIRED_COLUMNS,
    TARGET_COLUMN,
    TRAINING,
    TrainingConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class DatasetSplits:
    """Train / validation / test frames produced by a time aware split."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    stats: Dict[str, object] = field(default_factory=dict)

    def describe(self) -> str:
        return (
            f"train={len(self.train):,} rows "
            f"(fraud={int(self.train[TARGET_COLUMN].sum()):,}) | "
            f"validation={len(self.validation):,} rows "
            f"(fraud={int(self.validation[TARGET_COLUMN].sum()):,}) | "
            f"test={len(self.test):,} rows "
            f"(fraud={int(self.test[TARGET_COLUMN].sum()):,})"
        )


def _read_csv(path: Path, max_rows: Optional[int]) -> pd.DataFrame:
    raw_frame = pd.read_csv(path, nrows=max_rows, encoding="utf-8-sig")

    # Check if standard PCA columns exist
    has_standard = all(col in raw_frame.columns for col in ["Time", "Amount", *PCA_FEATURES])
    if has_standard:
        dtypes = {column: "float32" for column in PCA_FEATURES}
        dtypes["Time"] = "float64"
        dtypes["Amount"] = "float64"
        return raw_frame.astype({k: v for k, v in dtypes.items() if k in raw_frame.columns})

    # Adapt custom dataset columns to standard schema
    col_map_lower = {str(c).strip().lstrip("\ufeff").lower(): c for c in raw_frame.columns}

    # 1. Target column
    target_col = None
    for cand in ["class", "target", "label", "fraud", "is_fraud"]:
        if cand in col_map_lower:
            target_col = col_map_lower[cand]
            break

    # 2. Time column
    if "time" in col_map_lower:
        time_series = pd.to_numeric(raw_frame[col_map_lower["time"]], errors="coerce").fillna(0.0)
    else:
        time_series = pd.Series(range(len(raw_frame)), dtype="float64")

    # 3. Amount column
    amount_col = None
    for cand in ["amount", "transaction_amount", "amt", "price", "val", "cost", "value"]:
        if cand in col_map_lower:
            amount_col = col_map_lower[cand]
            break

    exclude = {
        col_map_lower.get(k)
        for k in ["class", "target", "label", "fraud", "is_fraud", "customerid", "id", "time", "amount"]
        if k in col_map_lower
    }
    numeric_cols = [
        c
        for c in raw_frame.columns
        if c not in exclude and pd.to_numeric(raw_frame[c], errors="coerce").notnull().sum() > 0.5 * len(raw_frame)
    ]

    if amount_col:
        amount_series = pd.to_numeric(raw_frame[amount_col], errors="coerce").fillna(100.0)
    elif numeric_cols:
        amount_series = pd.to_numeric(raw_frame[numeric_cols[-1]], errors="coerce").abs().fillna(100.0)
    else:
        amount_series = pd.Series([100.0] * len(raw_frame), dtype="float64")

    data_dict: Dict[str, Any] = {"Time": time_series, "Amount": amount_series}
    for idx in range(1, 29):
        v_name = f"V{idx}"
        if v_name.lower() in col_map_lower:
            data_dict[v_name] = pd.to_numeric(raw_frame[col_map_lower[v_name.lower()]], errors="coerce").fillna(0.0).astype("float32")
        elif idx - 1 < len(numeric_cols):
            data_dict[v_name] = pd.to_numeric(raw_frame[numeric_cols[idx - 1]], errors="coerce").fillna(0.0).astype("float32")
        else:
            data_dict[v_name] = pd.Series([0.0] * len(raw_frame), dtype="float32")

    if target_col is not None:
        data_dict[TARGET_COLUMN] = pd.to_numeric(raw_frame[target_col], errors="coerce").fillna(0).astype("int8")
    elif TARGET_COLUMN in raw_frame.columns:
        data_dict[TARGET_COLUMN] = pd.to_numeric(raw_frame[TARGET_COLUMN], errors="coerce").fillna(0).astype("int8")

    return pd.DataFrame(data_dict)


def load_dataset(
    path: Path,
    max_rows: Optional[int] = None,
    require_target: bool = True,
) -> pd.DataFrame:
    """Read the transaction dataset from disk and validate its schema."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Set DATA_PATH in ml-engine/.env or place "
            "creditcard.csv in ml-engine/data/."
        )

    logger.info("Loading dataset from %s", path)
    frame = _read_csv(path, max_rows)

    missing = [column for column in RAW_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing) +
            f". Found columns: {list(frame.columns)[:8]}..."
        )
    if require_target and TARGET_COLUMN not in frame.columns:
        raise ValueError(
            f"Dataset is missing the '{TARGET_COLUMN}' label column, which is required "
            "for supervised training."
        )
    logger.info("Loaded %s rows x %s columns", f"{len(frame):,}", frame.shape[1])
    return frame


def clean_transactions(frame: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, object]]:
    """Clean the raw frame and report what was changed.

    Steps (PRD step_2_preprocessing):
      1. Remove duplicate records.
      2. Drop rows with missing values in required columns.
      3. Validate numerical ranges (no negative Amount or Time).
      4. Coerce the target label to integers.
    """
    report: Dict[str, object] = {"rows_in": int(len(frame))}
    cleaned = frame.copy()

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    report["duplicates_removed"] = int(before - len(cleaned))

    required = [column for column in RAW_REQUIRED_COLUMNS if column in cleaned.columns]
    before = len(cleaned)
    cleaned = cleaned.dropna(subset=required)
    report["rows_with_missing_values_dropped"] = int(before - len(cleaned))

    before = len(cleaned)
    cleaned = cleaned[(cleaned["Amount"] >= 0) & (cleaned["Time"] >= 0)]
    report["out_of_range_rows_dropped"] = int(before - len(cleaned))

    if TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = (
            pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce").fillna(0).astype("int8")
        )
        fraud_count = int(cleaned[TARGET_COLUMN].sum())
        report["fraud_rows"] = fraud_count
        report["legitimate_rows"] = int(len(cleaned) - fraud_count)
        report["fraud_rate"] = float(fraud_count / len(cleaned)) if len(cleaned) else 0.0
        report["imbalance_ratio"] = (
            float((len(cleaned) - fraud_count) / fraud_count) if fraud_count else None
        )

    cleaned = cleaned.reset_index(drop=True)
    report["rows_out"] = int(len(cleaned))
    report["amount_min"] = float(cleaned["Amount"].min()) if len(cleaned) else 0.0
    report["amount_max"] = float(cleaned["Amount"].max()) if len(cleaned) else 0.0
    report["amount_mean"] = float(cleaned["Amount"].mean()) if len(cleaned) else 0.0
    report["time_min"] = float(cleaned["Time"].min()) if len(cleaned) else 0.0
    report["time_max"] = float(cleaned["Time"].max()) if len(cleaned) else 0.0
    return cleaned, report


def time_aware_split(
    frame: pd.DataFrame,
    config: TrainingConfig = TRAINING,
) -> DatasetSplits:
    """Split chronologically so no future transaction leaks into training.

    The dataset stores ``Time`` as seconds elapsed since the first transaction,
    so sorting by ``Time`` reproduces the original event order.
    """
    ordered = frame.sort_values("Time", kind="mergesort").reset_index(drop=True)

    total = len(ordered)
    train_end = int(total * config.train_fraction)
    validation_end = train_end + int(total * config.validation_fraction)

    train = ordered.iloc[:train_end].copy()
    validation = ordered.iloc[train_end:validation_end].copy()
    test = ordered.iloc[validation_end:].copy()

    stats: Dict[str, object] = {
        "split_method": "time_aware",
        "total_rows": int(total),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "train_time_range": [float(train["Time"].min()) if len(train) else 0.0, float(train["Time"].max()) if len(train) else 0.0],
        "validation_time_range": [
            float(validation["Time"].min()) if len(validation) else 0.0,
            float(validation["Time"].max()) if len(validation) else 0.0,
        ],
        "test_time_range": [float(test["Time"].min()) if len(test) else 0.0, float(test["Time"].max()) if len(test) else 0.0],
    }
    if TARGET_COLUMN in ordered.columns:
        stats["train_fraud"] = int(train[TARGET_COLUMN].sum())
        stats["validation_fraud"] = int(validation[TARGET_COLUMN].sum())
        stats["test_fraud"] = int(test[TARGET_COLUMN].sum())

    splits = DatasetSplits(train=train, validation=validation, test=test, stats=stats)
    logger.info("Time aware split -> %s", splits.describe())
    return splits


def class_distribution(labels: "pd.Series | np.ndarray") -> Dict[str, object]:
    """Summarise class imbalance for reporting (PRD testing_strategy.model_tests)."""
    values = np.asarray(labels)
    total = int(values.size)
    positives = int(values.sum())
    negatives = total - positives
    return {
        "total": total,
        "fraud": positives,
        "legitimate": negatives,
        "fraud_percentage": round(100.0 * positives / total, 4) if total else 0.0,
        "negative_to_positive_ratio": round(negatives / positives, 2) if positives else None,
    }


def leakage_check(feature_columns: List[str]) -> Dict[str, object]:
    """Assert the target never appears among model inputs."""
    offenders = [column for column in feature_columns if column.lower() in {"class", "is_fraud", "label"}]
    return {"passed": not offenders, "offending_columns": offenders}
