"""Dataset discovery, delimiter detection, loading, and validation utilities."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

PRIMARY_DATASET_PATH = DATA_DIR / "student_data.csv"
ROOT_DATASET_PATH = PROJECT_ROOT / "student_data.csv"

EXPECTED_NUMERIC_BOUNDS: Dict[str, Tuple[float, float]] = {
    "age": (10, 30),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 10),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 150),
    "G1": (0, 20),
    "G2": (0, 20),
    "G3": (0, 20),
}

EXPECTED_BINARY_CATEGORICALS = {
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
}

UNNAMED_COL_PATTERN = re.compile(r"^Unnamed:\s*\d+$", re.IGNORECASE)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the required student CSV dataset cannot be located."""


class DatasetValidationError(ValueError):
    """Raised when the loaded dataset fails structural or data-type checks."""


def resolve_dataset_path(csv_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the student dataset CSV path without generating fake data.

    Checks ``data/student_data.csv`` first, then ``student_data.csv`` in the
    project root unless an explicit path is provided.
    """
    if csv_path is not None:
        candidate = Path(csv_path)
        if candidate.suffix.lower() == ".ipynb":
            raise DatasetValidationError(
                f"Provided file '{candidate}' is a Jupyter notebook (.ipynb), not a CSV dataset. "
                "Please supply the actual CSV dataset at 'data/student_data.csv'."
            )
        if not candidate.exists() or not candidate.is_file():
            raise DatasetNotFoundError(
                f"Dataset CSV not found at: {candidate}\n"
                "Please place your student CSV file at 'data/student_data.csv' "
                "(or 'student_data.csv' in the project root) before running training or the app."
            )
        return candidate

    for default_path in (PRIMARY_DATASET_PATH, ROOT_DATASET_PATH):
        if default_path.exists() and default_path.is_file():
            return default_path

    raise DatasetNotFoundError(
        "Required student dataset CSV is missing.\n"
        f"Expected file at: {PRIMARY_DATASET_PATH} (or {ROOT_DATASET_PATH}).\n"
        "Model training has been stopped. Please add the actual CSV file and retry."
    )


def detect_csv_delimiter(file_path: Path) -> str:
    """Detect whether a CSV file is comma-separated or semicolon-separated."""
    sample_lines: List[str] = []
    with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                sample_lines.append(stripped)
            if len(sample_lines) >= 5:
                break

    if not sample_lines:
        raise DatasetValidationError(f"Dataset file '{file_path}' is empty.")

    header = sample_lines[0]
    comma_count = header.count(",")
    semicolon_count = header.count(";")

    if semicolon_count > comma_count and semicolon_count > 0:
        return ";"
    if comma_count > 0:
        return ","

    sample_text = "\n".join(sample_lines)
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t")
        if dialect.delimiter in (",", ";"):
            return dialect.delimiter
    except csv.Error:
        pass

    raise DatasetValidationError(
        f"Could not detect a valid comma or semicolon delimiter in '{file_path}'. "
        "Please verify that the file is a valid CSV."
    )


def validate_and_summarize_dataframe(
    df: pd.DataFrame,
    source_path: Optional[Path] = None,
    delimiter: str = ",",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate column structure, data types, nulls, duplicates, and unusual values."""
    if df is None or df.empty:
        raise DatasetValidationError("Loaded CSV dataset contains zero rows.")

    working = df.copy()
    working.columns = [str(col).strip() for col in working.columns]

    raw_rows, raw_cols = working.shape

    # Drop unnecessary index columns such as 'Unnamed: 0'
    unnamed_cols = [col for col in working.columns if UNNAMED_COL_PATTERN.match(col)]
    if unnamed_cols:
        working = working.drop(columns=unnamed_cols)

    if working.shape[1] < 2:
        raise DatasetValidationError(
            "Dataset has fewer than 2 usable columns after removing index columns. "
            "Check the CSV delimiter and header format."
        )

    if "G3" not in working.columns:
        raise DatasetValidationError(
            "Required target column 'G3' (final examination grade) was not found in the dataset. "
            f"Detected columns: {list(working.columns)}"
        )

    # Trim whitespace on string-like columns
    for col in working.columns:
        if pd.api.types.is_string_dtype(working[col]) or working[col].dtype == object:
            working[col] = working[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    # Validate numeric columns that are present in the dataset
    numeric_cols_present: List[str] = []
    categorical_cols_present: List[str] = []
    out_of_range_warnings: Dict[str, int] = {}

    for col in working.columns:
        if col in EXPECTED_NUMERIC_BOUNDS:
            converted = pd.to_numeric(working[col], errors="coerce")
            non_null_original = working[col].notna().sum()
            non_null_converted = converted.notna().sum()
            if non_null_original > 0 and non_null_converted == 0:
                raise DatasetValidationError(
                    f"Column '{col}' is expected to be numeric, but contains non-numeric values."
                )
            working[col] = converted
            numeric_cols_present.append(col)

            low, high = EXPECTED_NUMERIC_BOUNDS[col]
            invalid_mask = working[col].notna() & ((working[col] < low) | (working[col] > high))
            invalid_count = int(invalid_mask.sum())
            if invalid_count > 0:
                out_of_range_warnings[col] = invalid_count
        elif pd.api.types.is_numeric_dtype(working[col]):
            numeric_cols_present.append(col)
        else:
            categorical_cols_present.append(col)

    if working["G3"].notna().sum() == 0:
        raise DatasetValidationError("Target column 'G3' has no valid numeric values.")

    if "G3" in out_of_range_warnings:
        raise DatasetValidationError(
            "Target column 'G3' contains values outside the expected 0–20 grading scale."
        )

    missing_by_col = {
        col: int(count) for col, count in working.isna().sum().items() if int(count) > 0
    }
    duplicate_count = int(working.duplicated().sum())

    zero_g3_count = int((working["G3"] == 0).sum())
    zero_g2_count = int((working["G2"] == 0).sum()) if "G2" in working.columns else 0
    high_absences_count = (
        int((working["absences"] > 30).sum()) if "absences" in working.columns else 0
    )
    max_absences = (
        float(working["absences"].max()) if "absences" in working.columns else None
    )

    g3_series = working["G3"].dropna()
    summary: Dict[str, Any] = {
        "file_path": str(source_path) if source_path else "in-memory",
        "delimiter": delimiter,
        "raw_rows": int(raw_rows),
        "raw_columns": int(raw_cols),
        "removed_index_columns": unnamed_cols,
        "total_records": int(working.shape[0]),
        "total_columns": int(working.shape[1]),
        "columns_present": list(working.columns),
        "numeric_columns": numeric_cols_present,
        "categorical_columns": categorical_cols_present,
        "missing_values_total": int(sum(missing_by_col.values())),
        "missing_values_by_column": missing_by_col,
        "duplicate_rows": duplicate_count,
        "out_of_range_warnings": out_of_range_warnings,
        "unusual_values": {
            "zero_g3_count": zero_g3_count,
            "zero_g2_count": zero_g2_count,
            "high_absences_gt_30_count": high_absences_count,
            "max_absences": max_absences,
        },
        "g3_stats": {
            "mean": round(float(g3_series.mean()), 4),
            "median": round(float(g3_series.median()), 3),
            "std": round(float(g3_series.std()), 4),
            "min": float(g3_series.min()),
            "max": float(g3_series.max()),
        },
    }
    return working, summary


def load_dataset(
    csv_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and validate the student performance CSV dataset."""
    resolved_path = resolve_dataset_path(csv_path)
    delimiter = detect_csv_delimiter(resolved_path)

    try:
        raw_df = pd.read_csv(
            resolved_path,
            sep=delimiter,
            encoding="utf-8-sig",
            na_values=["", "NA", "N/A", "null", "NULL", "None", "?"],
        )
    except Exception as exc:
        raise DatasetValidationError(
            f"Failed to parse CSV file '{resolved_path}' with delimiter '{delimiter}': {exc}"
        ) from exc

    return validate_and_summarize_dataframe(raw_df, source_path=resolved_path, delimiter=delimiter)
