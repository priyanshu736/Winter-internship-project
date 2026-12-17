"""Feature selection policy, data cleaning, and Scikit-learn preprocessing pipelines."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "G3"

# Explicitly forbid the target and any grade-derived columns to prevent data leakage.
FORBIDDEN_LEAKY_COLUMNS = {
    "G3",
    "Avg Score",
    "avg_score",
    "Avg_Score",
    "Performance Category",
    "performance_category",
    "Performance_Category",
}

# Sensitive demographic, family-background, and lifestyle columns excluded by default
# to support fair, non-discriminatory educational predictions.
EXCLUDED_SENSITIVE_COLUMNS: Dict[str, str] = {
    "school": "Institution identifier excluded to avoid school-level stereotyping.",
    "sex": "Protected demographic attribute excluded for fairness.",
    "age": "Demographic attribute excluded by default.",
    "address": "Urban/rural residential attribute excluded to avoid socioeconomic proxy bias.",
    "famsize": "Family size excluded as non-instructional family background.",
    "Pstatus": "Parental cohabitation status excluded as sensitive family background.",
    "Medu": "Mother's education excluded as family socioeconomic background.",
    "Fedu": "Father's education excluded as family socioeconomic background.",
    "Mjob": "Mother's occupation excluded as family socioeconomic background.",
    "Fjob": "Father's occupation excluded as family socioeconomic background.",
    "reason": "School choice reason excluded as non-behavioral context.",
    "guardian": "Primary guardian identity excluded as family-structure attribute.",
    "nursery": "Past nursery attendance excluded as distant family-history attribute.",
    "romantic": "Personal romantic relationship status excluded for student privacy.",
    "famrel": "Family relationship quality excluded as sensitive family attribute.",
    "freetime": "Leisure time rating excluded as indirect lifestyle attribute.",
    "goout": "Social outing rating excluded as indirect lifestyle attribute.",
    "Dalc": "Workday alcohol consumption excluded as sensitive personal behavior.",
    "Walc": "Weekend alcohol consumption excluded as sensitive personal behavior.",
    "health": "Self-reported health rating excluded as sensitive personal attribute.",
}

EARLY_NUMERIC_FEATURES: List[str] = [
    "studytime",
    "failures",
    "traveltime",
    "absences",
]

EARLY_CATEGORICAL_FEATURES: List[str] = [
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "higher",
    "internet",
]

MIDTERM_EXTRA_NUMERIC_FEATURES: List[str] = ["G1", "G2"]

FEATURE_METADATA: Dict[str, Dict[str, Any]] = {
    "studytime": {
        "label": "Weekly Study Time",
        "section": "A. Academic Information",
        "kind": "numeric",
        "min": 1,
        "max": 4,
        "default": 2,
        "options": {
            1: "1 — Less than 2 hours/week",
            2: "2 — 2 to 5 hours/week",
            3: "3 — 5 to 10 hours/week",
            4: "4 — More than 10 hours/week",
        },
        "why_selected": "Directly reflects weekly academic effort and self-directed study habits.",
    },
    "failures": {
        "label": "Past Academic Failures",
        "section": "A. Academic Information",
        "kind": "numeric",
        "min": 0,
        "max": 3,
        "default": 0,
        "why_selected": "Captures prior course repetitions and need for foundational academic scaffolding.",
    },
    "G1": {
        "label": "First-Period Grade (G1)",
        "section": "A. Academic Information",
        "kind": "numeric",
        "min": 0,
        "max": 20,
        "default": 11,
        "why_selected": "Measures early-term mastery after the first evaluation period (Midterm model only).",
    },
    "G2": {
        "label": "Second-Period Grade (G2)",
        "section": "A. Academic Information",
        "kind": "numeric",
        "min": 0,
        "max": 20,
        "default": 11,
        "why_selected": "Captures recent midterm academic trajectory before final exams (Midterm model only).",
    },
    "absences": {
        "label": "School Absences",
        "section": "B. Attendance",
        "kind": "numeric",
        "min": 0,
        "max": 93,
        "default": 4,
        "why_selected": "Tracks classroom attendance consistency and missed instructional hours.",
    },
    "schoolsup": {
        "label": "Extra School Educational Support",
        "section": "C. Educational Support",
        "kind": "categorical",
        "options": ["no", "yes"],
        "default": "no",
        "why_selected": "Indicates whether the student currently receives institutional tutoring or support.",
    },
    "famsup": {
        "label": "Family Educational Support",
        "section": "C. Educational Support",
        "kind": "categorical",
        "options": ["yes", "no"],
        "default": "yes",
        "why_selected": "Captures availability of structured study encouragement and help at home.",
    },
    "paid": {
        "label": "Extra Paid Classes",
        "section": "C. Educational Support",
        "kind": "categorical",
        "options": ["no", "yes"],
        "default": "no",
        "why_selected": "Reflects participation in supplementary subject-specific instruction.",
    },
    "activities": {
        "label": "Extra-Curricular Activities",
        "section": "C. Educational Support",
        "kind": "categorical",
        "options": ["yes", "no"],
        "default": "yes",
        "why_selected": "Indicates structured engagement in school clubs, sports, or academic enrichment.",
    },
    "higher": {
        "label": "Desire for Higher Education",
        "section": "C. Educational Support",
        "kind": "categorical",
        "options": ["yes", "no"],
        "default": "yes",
        "why_selected": "Reflects long-term educational motivation and academic goal orientation.",
    },
    "internet": {
        "label": "Home Internet Access",
        "section": "C. Educational Support",
        "kind": "categorical",
        "options": ["yes", "no"],
        "default": "yes",
        "why_selected": "Measures digital access to online learning materials and research resources.",
    },
    "traveltime": {
        "label": "Home-to-School Travel Time",
        "section": "D. Other Selected Educational Features",
        "kind": "numeric",
        "min": 1,
        "max": 4,
        "default": 1,
        "options": {
            1: "1 — Under 15 minutes",
            2: "2 — 15 to 30 minutes",
            3: "3 — 30 minutes to 1 hour",
            4: "4 — Over 1 hour",
        },
        "why_selected": "Captures daily commute load that can constrain after-school study capacity.",
    },
}


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean validated dataset without altering legitimate student distributions."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Remove rows with missing target G3 since supervised training requires a target
    missing_target_rows = int(cleaned[TARGET_COLUMN].isna().sum())
    if missing_target_rows > 0:
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN])

    # Remove exact duplicate records if present
    duplicate_rows_removed = int(cleaned.duplicated().sum())
    if duplicate_rows_removed > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)

    # Normalize binary categorical strings to lowercase where present
    for col in EARLY_CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].map(
                lambda v: v.strip().lower() if isinstance(v, str) else v
            )

    # Clip absences to non-negative bounds and grades to [0, 20] only if out of bounds
    if "absences" in cleaned.columns:
        cleaned["absences"] = pd.to_numeric(cleaned["absences"], errors="coerce")
        cleaned.loc[cleaned["absences"] < 0, "absences"] = np.nan

    for grade_col in ("G1", "G2", "G3"):
        if grade_col in cleaned.columns:
            cleaned[grade_col] = pd.to_numeric(cleaned[grade_col], errors="coerce")
            cleaned[grade_col] = cleaned[grade_col].clip(lower=0, upper=20)

    report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "missing_target_rows_removed": missing_target_rows,
        "duplicate_rows_removed": duplicate_rows_removed,
    }
    return cleaned, report


def get_scenario_features(
    df: pd.DataFrame,
    scenario: str,
) -> Tuple[List[str], List[str]]:
    """Return validated numeric and categorical input feature lists for a scenario.

    Scenarios:
        - ``early``: Educationally relevant pre-exam features (strictly excludes G1, G2, G3).
        - ``midterm``: Same educational features plus G1 and G2 (strictly excludes G3).
    """
    scenario_key = scenario.strip().lower()
    if scenario_key not in {"early", "midterm"}:
        raise ValueError(f"Unsupported scenario '{scenario}'. Choose 'early' or 'midterm'.")

    available_cols = set(df.columns)
    num_features = [c for c in EARLY_NUMERIC_FEATURES if c in available_cols]
    cat_features = [c for c in EARLY_CATEGORICAL_FEATURES if c in available_cols]

    if scenario_key == "midterm":
        missing_midterm = [c for c in MIDTERM_EXTRA_NUMERIC_FEATURES if c not in available_cols]
        if missing_midterm:
            raise ValueError(
                f"Midterm model requires columns {MIDTERM_EXTRA_NUMERIC_FEATURES}, "
                f"but missing: {missing_midterm}"
            )
        num_features = num_features + MIDTERM_EXTRA_NUMERIC_FEATURES

    all_selected = num_features + cat_features
    if not all_selected:
        raise ValueError("No valid educational feature columns were found in the dataset.")

    # Hard anti-leakage assertion
    leakage_overlap = set(all_selected).intersection(FORBIDDEN_LEAKY_COLUMNS)
    if leakage_overlap:
        raise RuntimeError(f"Data leakage detected in selected features: {leakage_overlap}")

    if scenario_key == "early" and ({"G1", "G2"} & set(all_selected)):
        raise RuntimeError("Future examination grades G1/G2 leaked into Early scenario features.")

    return num_features, cat_features


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """Create a Scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")
