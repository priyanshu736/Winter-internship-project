"""Prediction inference, input validation, interpretation, and study recommendations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.data_loader import MODELS_DIR, REPORTS_DIR
from src.preprocessing import (
    EARLY_CATEGORICAL_FEATURES,
    EARLY_NUMERIC_FEATURES,
    FEATURE_METADATA,
    FORBIDDEN_LEAKY_COLUMNS,
    MIDTERM_EXTRA_NUMERIC_FEATURES,
)

EARLY_MODEL_PATH = MODELS_DIR / "early_model.joblib"
MIDTERM_MODEL_PATH = MODELS_DIR / "midterm_model.joblib"
EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation.json"

ESTIMATE_DISCLAIMER = (
    "Predictions are statistical estimates derived from historical academic records "
    "and carry natural uncertainty (especially in Early Prediction before exam grades G1/G2 "
    "are available). Predictions must NOT be used as the sole basis for grading, tracking, "
    "or disciplinary decisions about any student."
)


class ModelNotFoundError(FileNotFoundError):
    """Raised when a saved model pipeline or evaluation file is missing."""


class InputValidationError(ValueError):
    """Raised when user prediction inputs fail schema or range checks."""


def load_trained_pipeline(scenario: str, models_dir: Path = MODELS_DIR):
    """Load the pre-trained Scikit-learn Pipeline from Joblib without retraining."""
    key = scenario.strip().lower()
    if key == "early":
        model_path = models_dir / "early_model.joblib"
    elif key == "midterm":
        model_path = models_dir / "midterm_model.joblib"
    else:
        raise InputValidationError(f"Unsupported scenario '{scenario}'. Choose 'early' or 'midterm'.")

    if not model_path.exists():
        raise ModelNotFoundError(
            f"Pre-trained {key} model not found at '{model_path}'. "
            "Run `python -m src.train_model` first to train and save the models."
        )
    return joblib.load(model_path)


def load_evaluation_report(reports_dir: Path = REPORTS_DIR) -> Dict[str, Any]:
    """Load saved model evaluation JSON summary."""
    report_path = reports_dir / "model_evaluation.json"
    if not report_path.exists():
        raise ModelNotFoundError(
            f"Evaluation report not found at '{report_path}'. "
            "Run `python -m src.train_model` first."
        )
    return json.loads(report_path.read_text(encoding="utf-8"))


def _validate_numeric_field(name: str, value: Any, low: float, high: float) -> float:
    """Validate a single numeric input field against bounds."""
    if value is None or isinstance(value, bool):
        raise InputValidationError(f"Invalid value for '{name}': expected a number between {low} and {high}.")
    try:
        numeric_val = float(value)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(
            f"Invalid value for '{name}' ({value!r}): expected a number between {low} and {high}."
        ) from exc

    if math.isnan(numeric_val) or math.isinf(numeric_val):
        raise InputValidationError(f"Value for '{name}' cannot be NaN or infinite.")
    if numeric_val < low or numeric_val > high:
        raise InputValidationError(
            f"Value for '{name}' ({numeric_val:g}) is out of valid range [{low:g}, {high:g}]."
        )
    return numeric_val


def _validate_categorical_field(name: str, value: Any, allowed: List[str]) -> str:
    """Validate a categorical input field against allowed choices."""
    if not isinstance(value, str):
        raise InputValidationError(
            f"Invalid value for '{name}': expected one of {allowed}, got {value!r}."
        )
    normalized = value.strip().lower()
    if normalized not in allowed:
        raise InputValidationError(
            f"Unsupported option '{value}' for '{name}'. Allowed values: {allowed}."
        )
    return normalized


def validate_student_inputs(
    inputs: Dict[str, Any],
    scenario: str = "early",
    required_features: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Validate and normalize student prediction inputs for the selected scenario."""
    if not isinstance(inputs, dict):
        raise InputValidationError("Student inputs must be provided as a dictionary.")

    scenario_key = scenario.strip().lower()
    if scenario_key not in {"early", "midterm"}:
        raise InputValidationError(f"Invalid prediction scenario '{scenario}'. Choose 'early' or 'midterm'.")

    leaky_present = FORBIDDEN_LEAKY_COLUMNS.intersection(inputs.keys())
    if leaky_present:
        raise InputValidationError(
            f"Target or derived columns cannot be used as prediction inputs: {sorted(leaky_present)}."
        )

    if required_features is None:
        numeric_needed = list(EARLY_NUMERIC_FEATURES)
        if scenario_key == "midterm":
            numeric_needed.extend(MIDTERM_EXTRA_NUMERIC_FEATURES)
        cat_needed = list(EARLY_CATEGORICAL_FEATURES)
    else:
        numeric_needed = [
            col for col in required_features
            if FEATURE_METADATA.get(col, {}).get("kind") == "numeric"
        ]
        cat_needed = [
            col for col in required_features
            if FEATURE_METADATA.get(col, {}).get("kind") == "categorical"
        ]

    cleaned: Dict[str, Any] = {}
    bounds_map: Dict[str, tuple[float, float]] = {
        "studytime": (1, 4),
        "failures": (0, 10),
        "traveltime": (1, 4),
        "absences": (0, 150),
        "G1": (0, 20),
        "G2": (0, 20),
    }

    for col in numeric_needed:
        if col not in inputs:
            raise InputValidationError(f"Missing required numeric field '{col}'.")
        low, high = bounds_map.get(col, (0, 100))
        cleaned[col] = _validate_numeric_field(col, inputs[col], low, high)

    for col in cat_needed:
        if col not in inputs:
            raise InputValidationError(f"Missing required categorical field '{col}'.")
        allowed = FEATURE_METADATA.get(col, {}).get("options", ["yes", "no"])
        cleaned[col] = _validate_categorical_field(col, inputs[col], allowed)

    return cleaned


def interpret_predicted_grade(
    predicted_grade: float,
    pass_threshold: float = 10.0,
    scenario: str = "early",
) -> Dict[str, Any]:
    """Produce a supportive, transparent interpretation of a predicted 0–20 grade."""
    passes = predicted_grade >= pass_threshold

    if predicted_grade >= max(16.0, pass_threshold + 4.0):
        band = "Strong Academic Standing"
        tone = "positive"
        summary = (
            f"The estimated score ({predicted_grade:.2f}/20) places this profile well above "
            f"the configured pass threshold ({pass_threshold:.1f}/20), indicating strong projected readiness."
        )
    elif predicted_grade >= pass_threshold + 2.0:
        band = "Satisfactory / Solid Progress"
        tone = "positive"
        summary = (
            f"The estimated score ({predicted_grade:.2f}/20) is comfortably above the pass threshold "
            f"({pass_threshold:.1f}/20), suggesting steady overall academic progress."
        )
    elif passes:
        band = "Passing — Monitor Consistency"
        tone = "moderate"
        summary = (
            f"The estimated score ({predicted_grade:.2f}/20) meets or slightly exceeds the pass threshold "
            f"({pass_threshold:.1f}/20). Maintaining regular attendance and study habits will help protect this margin."
        )
    elif predicted_grade >= max(0.0, pass_threshold - 2.0):
        band = "Borderline — Additional Support Recommended"
        tone = "support"
        summary = (
            f"The estimated score ({predicted_grade:.2f}/20) falls just below the configured pass threshold "
            f"({pass_threshold:.1f}/20). Timely study adjustments and instructor check-ins can meaningfully improve outcomes."
        )
    else:
        band = "Needs Targeted Academic Support"
        tone = "support"
        summary = (
            f"The estimated score ({predicted_grade:.2f}/20) falls below the configured pass threshold "
            f"({pass_threshold:.1f}/20). Proactive tutoring, attendance support, and structured revision are advisable."
        )

    scenario_note = (
        "Because this is an Early Prediction without midterm examination scores (G1, G2), "
        "individual outcomes may vary substantially from the point estimate."
        if scenario == "early"
        else "This Midterm Prediction incorporates Period 1 (G1) and Period 2 (G2) performance, "
        "though final exam preparation and attendance remain influential."
    )

    return {
        "band": band,
        "tone": tone,
        "passes_threshold": bool(passes),
        "threshold_status": (
            f"Above Pass Threshold (>= {pass_threshold:.1f}/20)"
            if passes
            else f"Below Pass Threshold (< {pass_threshold:.1f}/20)"
        ),
        "summary": summary,
        "scenario_note": scenario_note,
    }


def identify_associated_factors(
    cleaned_inputs: Dict[str, Any],
    scenario: str,
) -> List[Dict[str, str]]:
    """Highlight input characteristics historically associated with predicted outcomes.

    Uses strictly non-causal language to avoid implying proof of causation.
    """
    factors: List[Dict[str, str]] = []

    if scenario == "midterm":
        g1 = float(cleaned_inputs["G1"])
        g2 = float(cleaned_inputs["G2"])
        delta = g2 - g1
        if g2 >= 14:
            factors.append(
                {
                    "factor": f"Second-Period Grade (G2 = {g2:g}/20)",
                    "association": "Associated with stronger final score",
                    "detail": "Higher Period 2 scores strongly align with higher final exam results in historical records.",
                }
            )
        elif g2 < 10:
            factors.append(
                {
                    "factor": f"Second-Period Grade (G2 = {g2:g}/20)",
                    "association": "Associated with lower final score",
                    "detail": "Period 2 marks below 10/20 frequently coincide with lower final scores without targeted follow-up.",
                }
            )
        if delta >= 2:
            factors.append(
                {
                    "factor": f"Positive Midterm Trajectory (G1={g1:g} -> G2={g2:g})",
                    "association": "Upward trend noted",
                    "detail": "Improving performance between Period 1 and Period 2 aligns with positive momentum.",
                }
            )
        elif delta <= -2:
            factors.append(
                {
                    "factor": f"Declining Midterm Trajectory (G1={g1:g} -> G2={g2:g})",
                    "association": "Downward trend noted",
                    "detail": "A drop from Period 1 to Period 2 often signals recent topic gaps worth reviewing.",
                }
            )

    failures = int(cleaned_inputs.get("failures", 0))
    if failures > 0:
        factors.append(
            {
                "factor": f"Past Academic Failures ({failures})",
                "association": "Historically associated with lower grades",
                "detail": "Students with prior course repetitions show lower average G3 scores in the dataset.",
            }
        )
    else:
        factors.append(
            {
                "factor": "Past Academic Failures (0)",
                "association": "Historically associated with steadier outcomes",
                "detail": "Zero prior repetitions aligns with stronger baseline course progression.",
            }
        )

    absences = int(cleaned_inputs.get("absences", 0))
    if absences >= 10:
        factors.append(
            {
                "factor": f"High Absences ({absences} sessions)",
                "association": "May limit classroom continuity",
                "detail": "Frequent missed classes reduce exposure to guided instruction and formative feedback.",
            }
        )
    elif absences <= 2:
        factors.append(
            {
                "factor": f"Low Absences ({absences} sessions)",
                "association": "Consistent attendance",
                "detail": "Regular class attendance helps maintain instructional continuity.",
            }
        )

    studytime = int(cleaned_inputs.get("studytime", 2))
    if studytime >= 3:
        factors.append(
            {
                "factor": f"Weekly Study Time (Level {studytime}/4)",
                "association": "Associated with stronger preparation",
                "detail": "Studying 5+ hours weekly generally aligns with higher average examination performance.",
            }
        )
    elif studytime == 1:
        factors.append(
            {
                "factor": "Weekly Study Time (Level 1/4: <2 hrs/week)",
                "association": "Limited independent practice",
                "detail": "Fewer than 2 weekly study hours leaves less margin for consolidating complex material.",
            }
        )

    if cleaned_inputs.get("higher") == "no":
        factors.append(
            {
                "factor": "Higher Education Aspiration (No)",
                "association": "Associated with lower average G3",
                "detail": "Long-term educational goals in the dataset correlate with stronger engagement.",
            }
        )

    if cleaned_inputs.get("schoolsup") == "yes":
        factors.append(
            {
                "factor": "School Educational Support (Yes)",
                "association": "Extra instructional support active",
                "detail": "Note: In historical school data, students enrolled in remedial support often entered with prior academic difficulty.",
            }
        )

    return factors[:5]


def generate_study_recommendations(
    cleaned_inputs: Dict[str, Any],
    predicted_grade: float,
    pass_threshold: float,
    scenario: str,
) -> List[Dict[str, str]]:
    """Generate transparent, respectful, rule-based practical study recommendations."""
    recommendations: List[Dict[str, str]] = []

    studytime = int(cleaned_inputs.get("studytime", 2))
    absences = int(cleaned_inputs.get("absences", 0))
    failures = int(cleaned_inputs.get("failures", 0))
    schoolsup = cleaned_inputs.get("schoolsup", "no")
    famsup = cleaned_inputs.get("famsup", "yes")
    internet = cleaned_inputs.get("internet", "yes")
    traveltime = int(cleaned_inputs.get("traveltime", 1))

    if studytime <= 2:
        recommendations.append(
            {
                "priority": "High" if studytime == 1 else "Medium",
                "category": "Study Routine",
                "title": "Establish a Consistent Weekly Study Schedule",
                "advice": (
                    "Aim to gradually build up to 5+ hours of focused weekly review using short, "
                    "distraction-free study blocks (e.g., 45 minutes per session with active practice problems)."
                ),
            }
        )

    if absences >= 10:
        recommendations.append(
            {
                "priority": "High",
                "category": "Attendance",
                "title": "Prioritize Regular Attendance and Catch-Up Notes",
                "advice": (
                    f"With {absences} recorded absences, prioritizing consistent class attendance and "
                    "scheduling time to review missed topics with classmates or teachers can prevent cumulative gaps."
                ),
            }
        )
    elif absences >= 5:
        recommendations.append(
            {
                "priority": "Medium",
                "category": "Attendance",
                "title": "Keep Absences Low Before Key Assessments",
                "advice": (
                    f"With {absences} absences so far, prompt follow-up on missed lessons helps ensure "
                    "foundational concepts stay clear."
                ),
            }
        )

    if failures >= 1:
        recommendations.append(
            {
                "priority": "High",
                "category": "Academic Foundation",
                "title": "Arrange Targeted Support for Foundational Topics",
                "advice": (
                    "Because past course failures are present, working with an instructor or tutor "
                    "to identify core prerequisite gaps early can make current coursework much more manageable."
                ),
            }
        )

    if schoolsup == "no" and (predicted_grade < pass_threshold or failures >= 1):
        recommendations.append(
            {
                "priority": "High",
                "category": "Institutional Support",
                "title": "Explore Available School Support Programs",
                "advice": (
                    "Extra school support is currently marked 'No'. Consider discussing school tutoring "
                    "labs, teacher office hours, or peer mentoring options with an academic advisor."
                ),
            }
        )

    if scenario == "midterm":
        g1 = float(cleaned_inputs["G1"])
        g2 = float(cleaned_inputs["G2"])
        if g2 < pass_threshold or g2 < g1 - 1.5:
            recommendations.append(
                {
                    "priority": "High",
                    "category": "Exam Preparation",
                    "title": "Review Recent Period 1 & 2 Exam Gaps Early",
                    "advice": (
                        f"Comparing G1 ({g1:g}/20) and G2 ({g2:g}/20) suggests reviewing recent graded "
                        "assessments question-by-question with the instructor before final revision begins."
                    ),
                }
            )

    if internet == "no":
        recommendations.append(
            {
                "priority": "Medium",
                "category": "Learning Resources",
                "title": "Use Campus Library or Offline Study Materials",
                "advice": (
                    "Without reliable home internet, using school computer labs, library textbooks, "
                    "or downloaded practice worksheets can help maintain access to extra exercises."
                ),
            }
        )

    if traveltime >= 3:
        recommendations.append(
            {
                "priority": "Medium",
                "category": "Time Management",
                "title": "Buffer Study Time Around Daily Commute",
                "advice": (
                    "Longer daily travel times can reduce evening energy; consider brief flashcard review "
                    "during safe transit or scheduling key homework earlier in the afternoon."
                ),
            }
        )

    if predicted_grade < pass_threshold:
        recommendations.append(
            {
                "priority": "High",
                "category": "Guided Revision",
                "title": "Build a Structured Revision Plan with Teacher Guidance",
                "advice": (
                    f"Since the estimate ({predicted_grade:.2f}/20) is below the pass target ({pass_threshold:.1f}/20), "
                    "weekly check-ins with the subject teacher and timed practice quizzes can support steady improvement."
                ),
            }
        )
    elif famsup == "no" and predicted_grade < pass_threshold + 2.0:
        recommendations.append(
            {
                "priority": "Medium",
                "category": "Study Environment",
                "title": "Create a Quiet Accountability Routine",
                "advice": (
                    "Forming a small, supportive study group with classmates can provide consistent encouragement "
                    "and structured accountability."
                ),
            }
        )

    if not recommendations:
        recommendations.append(
            {
                "priority": "Reinforcement",
                "category": "Momentum",
                "title": "Maintain Current Habits and Challenge Practice",
                "advice": (
                    "Current study, attendance, and support indicators are well aligned. Continue consistent "
                    "revision, practice past examination papers, and seek stretch problems to deepen mastery."
                ),
            }
        )

    return recommendations


def predict_student_performance(
    inputs: Dict[str, Any],
    scenario: str = "early",
    pass_threshold: float = 10.0,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    pipeline: Optional[Any] = None,
    eval_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate inputs, run saved ML pipeline inference, and return rich interpretation."""
    scenario_key = scenario.strip().lower()
    if eval_report is None:
        eval_report = load_evaluation_report(reports_dir=reports_dir)
    scenario_info = eval_report["scenarios"][scenario_key]
    required_features = scenario_info["all_features"]

    cleaned_inputs = validate_student_inputs(
        inputs,
        scenario=scenario_key,
        required_features=required_features,
    )

    loaded_pipeline = pipeline if pipeline is not None else load_trained_pipeline(scenario_key, models_dir=models_dir)
    input_df = pd.DataFrame([cleaned_inputs], columns=required_features)

    raw_pred = float(loaded_pipeline.predict(input_df)[0])
    predicted_grade = round(float(np.clip(raw_pred, 0.0, 20.0)), 2)

    threshold_val = _validate_numeric_field("pass_threshold", pass_threshold, 0.0, 20.0)
    interpretation = interpret_predicted_grade(predicted_grade, threshold_val, scenario_key)
    factors = identify_associated_factors(cleaned_inputs, scenario_key)
    recommendations = generate_study_recommendations(
        cleaned_inputs, predicted_grade, threshold_val, scenario_key
    )

    return {
        "scenario": scenario_key,
        "scenario_title": scenario_info["title"],
        "model_name": scenario_info["best_model"],
        "model_cv_rmse": scenario_info["best_cv_metrics"]["RMSE"],
        "model_test_mae": scenario_info["best_test_metrics"]["MAE"],
        "model_test_rmse": scenario_info["best_test_metrics"]["RMSE"],
        "model_test_r2": scenario_info["best_test_metrics"]["R2"],
        "predicted_grade": predicted_grade,
        "raw_prediction": round(raw_pred, 4),
        "pass_threshold": round(threshold_val, 2),
        "interpretation": interpretation,
        "associated_factors": factors,
        "recommendations": recommendations,
        "validated_inputs": cleaned_inputs,
        "disclaimer": ESTIMATE_DISCLAIMER,
    }
