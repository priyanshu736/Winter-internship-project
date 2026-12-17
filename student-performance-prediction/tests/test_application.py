"""Automated tests for data validation, preprocessing, ML models, session state, charts, and Streamlit UI."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import (
    PRIMARY_DATASET_PATH,
    ROOT_DATASET_PATH,
    DatasetNotFoundError,
    DatasetValidationError,
    load_dataset,
)
from src.predict import (
    InputValidationError,
    load_evaluation_report,
    predict_student_performance,
    validate_student_inputs,
)
from src.preprocessing import (
    EARLY_CATEGORICAL_FEATURES,
    EXCLUDED_SENSITIVE_COLUMNS,
    FORBIDDEN_LEAKY_COLUMNS,
    clean_dataset,
    get_scenario_features,
)
from src.train_model import (
    EARLY_MODEL_PATH,
    EVALUATION_REPORT_PATH,
    MIDTERM_MODEL_PATH,
    train_all_models,
)
from src.visualizations import (
    plot_absences_vs_g3,
    plot_actual_vs_predicted,
    plot_all_support_overview,
    plot_average_g1_g2_g3_comparison,
    plot_categorical_distributions,
    plot_correlation_heatmap,
    plot_cv_score_comparison,
    plot_early_vs_midterm_comparison,
    plot_failures_vs_g3,
    plot_g1_g2_g3_comparison,
    plot_grade_distribution,
    plot_model_comparison_metrics,
    plot_performance_band_counts,
    plot_permutation_importance,
    plot_prediction_gauge,
    plot_prediction_vs_historical,
    plot_residual_analysis,
    plot_selected_metrics_comparison,
    plot_studytime_vs_g3,
    plot_support_comparison,
)


def test_dataset_files_exist_and_load():
    assert PRIMARY_DATASET_PATH.exists(), "data/student_data.csv must exist"
    assert ROOT_DATASET_PATH.exists(), "Root student_data.csv must exist"

    df, summary = load_dataset(PRIMARY_DATASET_PATH)
    assert len(df) == 395
    assert "G3" in df.columns
    assert summary["total_records"] == 395
    assert summary["missing_values_total"] == 0


def test_semicolon_csv_and_unnamed_index_removal(tmp_path: Path):
    df, _ = load_dataset(PRIMARY_DATASET_PATH)
    semi_df = df.head(20).copy()
    semi_df.insert(0, "Unnamed: 0", range(len(semi_df)))
    semi_path = tmp_path / "semicolon_students.csv"
    semi_df.to_csv(semi_path, sep=";", index=False)

    loaded_df, summary = load_dataset(semi_path)
    assert summary["delimiter"] == ";"
    assert "Unnamed: 0" in summary["removed_index_columns"]
    assert "Unnamed: 0" not in loaded_df.columns
    assert len(loaded_df) == 20


def test_missing_csv_and_notebook_rejected(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        load_dataset(tmp_path / "nonexistent.csv")

    fake_nb = tmp_path / "analysis.ipynb"
    fake_nb.write_text("{}", encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_dataset(fake_nb)


def test_no_data_leakage_and_sensitive_exclusion():
    df, _ = load_dataset(PRIMARY_DATASET_PATH)
    cleaned_df, _ = clean_dataset(df)

    cleaned_df["Avg Score"] = (cleaned_df["G1"] + cleaned_df["G2"] + cleaned_df["G3"]) / 3
    cleaned_df["Performance Category"] = "Medium"

    early_num, early_cat = get_scenario_features(cleaned_df, "early")
    mid_num, mid_cat = get_scenario_features(cleaned_df, "midterm")

    early_all = set(early_num + early_cat)
    mid_all = set(mid_num + mid_cat)

    assert not (early_all & FORBIDDEN_LEAKY_COLUMNS)
    assert not (mid_all & FORBIDDEN_LEAKY_COLUMNS)
    assert "G1" not in early_all and "G2" not in early_all
    assert "G1" in mid_all and "G2" in mid_all
    assert not (early_all & set(EXCLUDED_SENSITIVE_COLUMNS))
    assert not (mid_all & set(EXCLUDED_SENSITIVE_COLUMNS))


def test_models_saved_reload_and_predict(tmp_path: Path):
    assert EARLY_MODEL_PATH.exists(), "models/early_model.joblib must exist"
    assert MIDTERM_MODEL_PATH.exists(), "models/midterm_model.joblib must exist"
    assert EVALUATION_REPORT_PATH.exists(), "reports/model_evaluation.json must exist"

    early_pipe = joblib.load(EARLY_MODEL_PATH)
    midterm_pipe = joblib.load(MIDTERM_MODEL_PATH)
    assert hasattr(early_pipe, "predict")
    assert hasattr(midterm_pipe, "predict")

    report = load_evaluation_report()
    for sc_key in ("early", "midterm"):
        assert "permutation_importance_by_model" in report["scenarios"][sc_key]
        assert len(report["scenarios"][sc_key]["permutation_importance_by_model"]) == 4

    out = train_all_models(
        csv_path=PRIMARY_DATASET_PATH,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    assert (tmp_path / "models" / "early_model.joblib").exists()
    assert (tmp_path / "models" / "midterm_model.joblib").exists()
    assert (tmp_path / "reports" / "model_evaluation.json").exists()
    assert "early" in out["scenarios"] and "midterm" in out["scenarios"]


def test_early_and_midterm_predictions_and_validation():
    early_input = {
        "studytime": 3,
        "failures": 0,
        "traveltime": 1,
        "absences": 2,
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "higher": "yes",
        "internet": "yes",
    }
    early_res = predict_student_performance(early_input, scenario="early", pass_threshold=10.0)
    assert 0.0 <= early_res["predicted_grade"] <= 20.0
    assert early_res["recommendations"]
    assert early_res["associated_factors"]

    mid_input = {**early_input, "G1": 15, "G2": 16}
    mid_res = predict_student_performance(mid_input, scenario="midterm", pass_threshold=10.0)
    assert 0.0 <= mid_res["predicted_grade"] <= 20.0
    assert mid_res["interpretation"]["passes_threshold"] is True

    with pytest.raises(InputValidationError):
        validate_student_inputs({**early_input, "studytime": 9}, scenario="early")

    with pytest.raises(InputValidationError):
        validate_student_inputs({**early_input, "internet": "unknown"}, scenario="early")

    with pytest.raises(InputValidationError):
        validate_student_inputs({**early_input, "G1": 12}, scenario="midterm")

    with pytest.raises(InputValidationError):
        validate_student_inputs({**early_input, "G3": 18}, scenario="early")


def test_visualizations_return_figures():
    df, _ = load_dataset(PRIMARY_DATASET_PATH)
    df, _ = clean_dataset(df)
    report = load_evaluation_report()
    mid = report["scenarios"]["midterm"]

    figs = [
        plot_grade_distribution(df),
        plot_performance_band_counts(df),
        plot_g1_g2_g3_comparison(df),
        plot_average_g1_g2_g3_comparison(df),
        plot_studytime_vs_g3(df),
        plot_absences_vs_g3(df),
        plot_failures_vs_g3(df),
        plot_support_comparison(df, "schoolsup", "School Support vs G3"),
        plot_all_support_overview(df, EARLY_CATEGORICAL_FEATURES),
        plot_correlation_heatmap(df),
        plot_categorical_distributions(df, EARLY_CATEGORICAL_FEATURES),
        plot_prediction_gauge(14.5),
        plot_prediction_vs_historical(
            df,
            14.5,
            {"studytime": 3, "failures": 0, "absences": 2},
            pass_threshold=10.0,
        ),
        plot_model_comparison_metrics(mid["model_comparison"], mid["title"]),
        plot_selected_metrics_comparison(
            mid["model_comparison"],
            ["MAE", "RMSE", "R²"],
            "Midterm Prediction",
            mid["best_model"],
        ),
        plot_cv_score_comparison(mid["model_comparison"], "R²", "Midterm Prediction"),
        plot_early_vs_midterm_comparison(report),
        plot_actual_vs_predicted(
            mid["test_predictions"]["actual_g3"],
            mid["test_predictions"]["best_predicted_g3"],
            mid["best_model"],
        ),
        plot_residual_analysis(
            mid["test_predictions"]["best_predicted_g3"],
            mid["test_predictions"]["residuals"],
            mid["best_model"],
        ),
        plot_permutation_importance(mid["permutation_importance"], mid["best_model"]),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0


def test_streamlit_session_state_navigation_filters_models_and_history():
    app_path = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.run()
    assert not at.exception

    # Initial Dashboard empty prediction state & global pass_threshold default = 10.0
    assert at.session_state["pass_threshold"] == 10.0
    assert at.session_state["latest_prediction"] is None
    assert at.session_state["prediction_history"] == []
    dash_text = " ".join(i.value for i in at.info)
    assert "No student prediction has been generated yet" in dash_text

    # Page 2: Run Early Prediction
    at.sidebar.radio(key="selected_page").set_value("Student Performance Prediction").run()
    assert not at.exception
    # Confirm there is NO independent pass threshold widget on Page 2
    assert len(at.number_input) == 2  # only failures and absences

    at.selectbox(key="widget_studytime").set_value(3).run()
    at.number_input(key="widget_absences").set_value(2).run()
    at.button(key="predict_submit_btn").click().run()
    assert not at.exception
    assert at.session_state["latest_prediction"] is not None
    assert at.session_state["latest_prediction"]["scenario"] == "early"
    assert len(at.session_state["prediction_history"]) == 1

    # Switch to Midterm mode and run second prediction (higher grades)
    at.radio(key="widget_prediction_mode").set_value(
        "Midterm Prediction (After Period 1 & 2 Exams — Uses G1 & G2)"
    ).run()
    assert not at.exception
    at.slider(key="widget_g1").set_value(16).run()
    at.slider(key="widget_g2").set_value(17).run()
    at.button(key="predict_submit_btn").click().run()
    assert not at.exception
    assert at.session_state["latest_prediction"]["scenario"] == "midterm"
    mid_grade = at.session_state["latest_prediction"]["predicted_grade"]
    assert mid_grade > 14.0
    assert len(at.session_state["prediction_history"]) == 2

    # Navigate across ALL other pages and confirm zero history duplicates & state preserved
    at.sidebar.radio(key="selected_page").set_value("Home / Dashboard").run()
    assert not at.exception
    assert len(at.session_state["prediction_history"]) == 2
    assert at.session_state["latest_prediction"]["predicted_grade"] == mid_grade

    # Change global sidebar pass threshold and check consistency without duplicate history
    at.sidebar.slider(key="pass_threshold").set_value(15.0).run()
    assert not at.exception
    assert len(at.session_state["prediction_history"]) == 2

    # Page 3: Dataset Analysis filters + My Latest Prediction vs Historical Students
    at.sidebar.radio(key="selected_page").set_value("Dataset Analysis").run()
    assert not at.exception
    analysis_subheaders = " ".join(s.value for s in at.subheader)
    assert "MY LATEST PREDICTION VS HISTORICAL STUDENTS" in analysis_subheaders

    at.multiselect(key="da_filter_studytime").set_value([3, 4]).run()
    assert not at.exception
    at.multiselect(key="da_filter_failures").set_value([0]).run()
    assert not at.exception
    at.selectbox(key="da_filter_support").set_value("Has School Support (schoolsup = yes)").run()
    assert not at.exception

    # Page 4: Model Performance selectors across scenarios & algorithms
    at.sidebar.radio(key="selected_page").set_value("Model Performance").run()
    assert not at.exception
    at.radio(key="mp_scenario_selector").set_value("Midterm Prediction").run()
    assert not at.exception
    for algo in ("Dummy Regressor (Baseline)", "Linear Regression", "Ridge Regression", "Random Forest Regressor"):
        at.selectbox(key="mp_algo_selector").set_value(algo).run()
        assert not at.exception
    at.multiselect(key="mp_metrics_selector").set_value(["MAE", "MSE", "RMSE", "R²"]).run()
    assert not at.exception

    # Page 5: About the Project
    at.sidebar.radio(key="selected_page").set_value("About the Project").run()
    assert not at.exception

    # Return to Page 2 and verify latest prediction, mode, inputs, and history stayed intact
    at.sidebar.radio(key="selected_page").set_value("Student Performance Prediction").run()
    assert not at.exception
    assert len(at.session_state["prediction_history"]) == 2
    assert at.session_state["latest_prediction"]["predicted_grade"] == mid_grade
    assert at.session_state["latest_student_input"]["G1"] == 16
    assert at.session_state["latest_student_input"]["G2"] == 17
    assert at.session_state["selected_prediction_mode"].startswith("Midterm Prediction")

    # Test Clear Prediction (clears latest_prediction, keeps prediction_history)
    at.button(key="clear_prediction_btn").click().run()
    assert not at.exception
    assert at.session_state["latest_prediction"] is None
    assert len(at.session_state["prediction_history"]) == 2

    # Test Clear History confirmation flow (cancel then confirm)
    at.button(key="request_clear_history_btn").click().run()
    assert not at.exception
    assert at.session_state["confirm_clear_history"] is True
    at.button(key="cancel_clear_history_btn").click().run()
    assert len(at.session_state["prediction_history"]) == 2

    at.button(key="request_clear_history_btn").click().run()
    at.button(key="confirm_clear_history_btn").click().run()
    assert not at.exception
    assert at.session_state["prediction_history"] == []


def test_submission_artifacts_present():
    report_pdf = PROJECT_ROOT / "Project_Report.pdf"
    assert report_pdf.exists() and report_pdf.stat().st_size > 10_000

    screenshots_dir = PROJECT_ROOT / "screenshots"
    for fname in (
        "dashboard.png",
        "prediction_form.png",
        "prediction.png",
        "dataset_analysis.png",
        "model_performance.png",
    ):
        shot = screenshots_dir / fname
        assert shot.exists() and shot.stat().st_size > 10_000, f"Missing screenshot {fname}"
