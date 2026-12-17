"""Training, cross-validation, selection, and artifact export for Early and Midterm models."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

# Support direct script execution (`python src/train_model.py`) as well as `-m src.train_model`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import MODELS_DIR, REPORTS_DIR, load_dataset
from src.preprocessing import (
    EXCLUDED_SENSITIVE_COLUMNS,
    FEATURE_METADATA,
    TARGET_COLUMN,
    build_preprocessor,
    clean_dataset,
    get_scenario_features,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_SPLITS = 5

EARLY_MODEL_PATH = MODELS_DIR / "early_model.joblib"
MIDTERM_MODEL_PATH = MODELS_DIR / "midterm_model.joblib"
EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation.json"


def build_candidate_estimators() -> Dict[str, Any]:
    """Return baseline and candidate regression estimators for fair comparison."""
    return {
        "Dummy Regressor (Baseline)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0, random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ),
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R² regression metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def _compute_permutation_importances(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_cols: List[str],
) -> List[Dict[str, Any]]:
    """Compute held-out test permutation importance for a fitted pipeline."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="r2",
        n_jobs=1,
    )
    items: List[Dict[str, Any]] = []
    for idx, col in enumerate(feature_cols):
        items.append(
            {
                "feature": col,
                "label": FEATURE_METADATA.get(col, {}).get("label", col),
                "importance_mean": round(float(perm.importances_mean[idx]), 4),
                "importance_std": round(float(perm.importances_std[idx]), 4),
            }
        )
    items.sort(key=lambda item: item["importance_mean"], reverse=True)
    return items


def evaluate_scenario(
    cleaned_df: pd.DataFrame,
    scenario: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train, cross-validate, select, and test models for a single scenario."""
    numeric_features, categorical_features = get_scenario_features(cleaned_df, scenario)
    feature_cols = numeric_features + categorical_features

    X = cleaned_df[feature_cols]
    y = cleaned_df[TARGET_COLUMN]

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    candidate_results: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_predictions_by_model: Dict[str, List[float]] = {}

    for model_name, estimator in build_candidate_estimators().items():
        preprocessor = build_preprocessor(numeric_features, categorical_features)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", estimator),
            ]
        )

        # Cross-validation strictly on the training set for unbiased model selection
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )

        cv_mae = float(-cv_scores["test_mae"].mean())
        cv_mse = float(-cv_scores["test_mse"].mean())
        cv_rmse = float(-cv_scores["test_rmse"].mean())
        cv_rmse_std = float(cv_scores["test_rmse"].std())
        cv_r2 = float(cv_scores["test_r2"].mean())
        cv_r2_std = float(cv_scores["test_r2"].std())

        # Fit once on full training split and evaluate once on held-out test split
        pipeline.fit(X_train, y_train)
        raw_test_pred = pipeline.predict(X_test)
        clipped_test_pred = np.clip(raw_test_pred, 0.0, 20.0)
        test_metrics = compute_regression_metrics(y_test.to_numpy(), clipped_test_pred)

        fitted_pipelines[model_name] = pipeline
        test_predictions_by_model[model_name] = [round(float(v), 4) for v in clipped_test_pred]

        candidate_results.append(
            {
                "model": model_name,
                "is_baseline": model_name.startswith("Dummy"),
                "cv_mae": round(cv_mae, 4),
                "cv_mse": round(cv_mse, 4),
                "cv_rmse": round(cv_rmse, 4),
                "cv_rmse_std": round(cv_rmse_std, 4),
                "cv_r2": round(cv_r2, 4),
                "cv_r2_std": round(cv_r2_std, 4),
                "test_mae": test_metrics["MAE"],
                "test_mse": test_metrics["MSE"],
                "test_rmse": test_metrics["RMSE"],
                "test_r2": test_metrics["R2"],
            }
        )

    # Select best non-baseline model strictly using CV R² (tie-breaker: lowest CV RMSE)
    non_baseline = [row for row in candidate_results if not row["is_baseline"]]
    best_row = max(
        non_baseline,
        key=lambda row: (row["cv_r2"], -row["cv_rmse"]),
    )
    best_model_name = best_row["model"]
    best_pipeline = fitted_pipelines[best_model_name]

    # Compute permutation importance on held-out test split for all non-baseline models
    permutation_importance_by_model: Dict[str, List[Dict[str, Any]]] = {}
    for model_name, pipe in fitted_pipelines.items():
        if not model_name.startswith("Dummy"):
            permutation_importance_by_model[model_name] = _compute_permutation_importances(
                pipe, X_test, y_test, feature_cols
            )
    importances = permutation_importance_by_model[best_model_name]

    best_test_preds = np.array(test_predictions_by_model[best_model_name], dtype=float)
    actual_values = [round(float(v), 4) for v in y_test.to_numpy()]
    residuals = [round(float(a - p), 4) for a, p in zip(actual_values, best_test_preds)]

    scenario_payload: Dict[str, Any] = {
        "scenario": scenario,
        "title": (
            "Model A: Early Student Performance Prediction (Without G1 & G2)"
            if scenario == "early"
            else "Model B: Midterm Student Performance Prediction (With G1 & G2)"
        ),
        "description": (
            "Predicts final grade (G3) using only study habits, past academic failures, "
            "attendance, educational support, and commute burden before term exams."
            if scenario == "early"
            else "Predicts final grade (G3) after Period 1 (G1) and Period 2 (G2) exams "
            "are available alongside educational and attendance features."
        ),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "all_features": feature_cols,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "cv_folds": CV_SPLITS,
        "selection_criterion": "Highest 5-fold Cross-Validation R² on training split (tie-breaker: lowest CV RMSE)",
        "best_model": best_model_name,
        "best_cv_metrics": {
            "MAE": best_row["cv_mae"],
            "MSE": best_row["cv_mse"],
            "RMSE": best_row["cv_rmse"],
            "R2": best_row["cv_r2"],
        },
        "best_test_metrics": {
            "MAE": best_row["test_mae"],
            "MSE": best_row["test_mse"],
            "RMSE": best_row["test_rmse"],
            "R2": best_row["test_r2"],
        },
        "model_comparison": candidate_results,
        "permutation_importance": importances,
        "permutation_importance_by_model": permutation_importance_by_model,
        "test_predictions": {
            "actual_g3": actual_values,
            "best_predicted_g3": [round(float(v), 4) for v in best_test_preds],
            "residuals": residuals,
            "by_model": test_predictions_by_model,
        },
    }
    return best_pipeline, scenario_payload


def train_all_models(
    csv_path: Optional[Union[str, Path]] = None,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, Any]:
    """Load data, train Early & Midterm pipelines, save Joblib models and JSON report."""
    print("[1/5] Loading and validating student CSV dataset...")
    raw_df, dataset_summary = load_dataset(csv_path)
    print(
        f"      Loaded {dataset_summary['total_records']} records, "
        f"{dataset_summary['total_columns']} columns "
        f"(delimiter='{dataset_summary['delimiter']}')."
    )

    print("[2/5] Cleaning dataset and enforcing leakage-free feature policy...")
    cleaned_df, cleaning_report = clean_dataset(raw_df)
    indices = np.arange(len(cleaned_df))
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(
        f"      Cleaned rows: {cleaning_report['final_rows']} | "
        f"Train split: {len(train_idx)} | Test split: {len(test_idx)}"
    )

    print("[3/5] Training & cross-validating Model A (Early Prediction, no G1/G2)...")
    early_pipeline, early_report = evaluate_scenario(cleaned_df, "early", train_idx, test_idx)
    print(
        f"      Winner: {early_report['best_model']} | "
        f"CV R2={early_report['best_cv_metrics']['R2']:.4f}, "
        f"Test MAE={early_report['best_test_metrics']['MAE']:.4f}, "
        f"Test RMSE={early_report['best_test_metrics']['RMSE']:.4f}, "
        f"Test R2={early_report['best_test_metrics']['R2']:.4f}"
    )

    print("[4/5] Training & cross-validating Model B (Midterm Prediction, with G1 & G2)...")
    midterm_pipeline, midterm_report = evaluate_scenario(
        cleaned_df, "midterm", train_idx, test_idx
    )
    print(
        f"      Winner: {midterm_report['best_model']} | "
        f"CV R2={midterm_report['best_cv_metrics']['R2']:.4f}, "
        f"Test MAE={midterm_report['best_test_metrics']['MAE']:.4f}, "
        f"Test RMSE={midterm_report['best_test_metrics']['RMSE']:.4f}, "
        f"Test R2={midterm_report['best_test_metrics']['R2']:.4f}"
    )

    print("[5/5] Saving Joblib pipelines and model_evaluation.json...")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    early_path = models_dir / "early_model.joblib"
    midterm_path = models_dir / "midterm_model.joblib"
    report_path = reports_dir / "model_evaluation.json"

    joblib.dump(early_pipeline, early_path)
    joblib.dump(midterm_pipeline, midterm_path)

    evaluation_payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_splits": CV_SPLITS,
        "target_column": TARGET_COLUMN,
        "dataset_summary": dataset_summary,
        "cleaning_report": cleaning_report,
        "excluded_sensitive_columns": EXCLUDED_SENSITIVE_COLUMNS,
        "feature_metadata": FEATURE_METADATA,
        "scenarios": {
            "early": early_report,
            "midterm": midterm_report,
        },
        "saved_artifacts": {
            "early_model": str(early_path),
            "midterm_model": str(midterm_path),
            "evaluation_report": str(report_path),
        },
    }

    report_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")
    print(f"      Saved Early model   -> {early_path}")
    print(f"      Saved Midterm model -> {midterm_path}")
    print(f"      Saved Evaluation    -> {report_path}")
    return evaluation_payload


if __name__ == "__main__":
    train_all_models()
