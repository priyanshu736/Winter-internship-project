"""Smart Student Performance Prediction System — Connected 5-Page Streamlit Web Application."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st

from src.data_loader import (
    DatasetNotFoundError,
    DatasetValidationError,
    load_dataset,
)
from src.predict import (
    InputValidationError,
    ModelNotFoundError,
    generate_study_recommendations,
    interpret_predicted_grade,
    load_evaluation_report,
    load_trained_pipeline,
    predict_student_performance,
)
from src.preprocessing import (
    EARLY_CATEGORICAL_FEATURES,
    EARLY_NUMERIC_FEATURES,
    EXCLUDED_SENSITIVE_COLUMNS,
    FEATURE_METADATA,
    MIDTERM_EXTRA_NUMERIC_FEATURES,
    clean_dataset,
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
    plot_performance_band_counts,
    plot_permutation_importance,
    plot_prediction_gauge,
    plot_prediction_vs_historical,
    plot_residual_analysis,
    plot_selected_metrics_comparison,
    plot_studytime_vs_g3,
    plot_support_comparison,
)

PROJECT_ROOT = Path(__file__).resolve().parent
STYLE_PATH = PROJECT_ROOT / "assets" / "style.css"

PAGE_OPTIONS = [
    "Home / Dashboard",
    "Student Performance Prediction",
    "Dataset Analysis",
    "Model Performance",
    "About the Project",
]

QUERY_PAGE_MAP = {
    "dashboard": "Home / Dashboard",
    "home": "Home / Dashboard",
    "prediction": "Student Performance Prediction",
    "predict": "Student Performance Prediction",
    "analysis": "Dataset Analysis",
    "dataset": "Dataset Analysis",
    "models": "Model Performance",
    "model_performance": "Model Performance",
    "about": "About the Project",
}

MODE_EARLY_LABEL = "Early Prediction (Before G1 & G2 Exams)"
MODE_MIDTERM_LABEL = "Midterm Prediction (After Period 1 & 2 Exams — Uses G1 & G2)"

DEFAULT_STUDENT_INPUT: Dict[str, Any] = {
    "studytime": 2,
    "failures": 0,
    "G1": 11,
    "G2": 11,
    "absences": 4,
    "traveltime": 1,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "yes",
    "higher": "yes",
    "internet": "yes",
}

WIDGET_TO_FIELD_MAP: Dict[str, str] = {
    "widget_studytime": "studytime",
    "widget_failures": "failures",
    "widget_g1": "G1",
    "widget_g2": "G2",
    "widget_absences": "absences",
    "widget_traveltime": "traveltime",
    "widget_schoolsup": "schoolsup",
    "widget_famsup": "famsup",
    "widget_paid": "paid",
    "widget_activities": "activities",
    "widget_higher": "higher",
    "widget_internet": "internet",
}

ESTIMATE_NOTE_TEXT = (
    "This is a Machine Learning estimate based on historical student records. "
    "Actual examination results may differ."
)

st.set_page_config(
    page_title="Smart Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Session State & Caching Helpers
# ---------------------------------------------------------------------------
def initialize_session_state() -> None:
    """Initialize required global session state keys once per browser session."""
    if "selected_page" not in st.session_state:
        qp_page = st.query_params.get("page", "")
        if isinstance(qp_page, list):
            qp_page = qp_page[0] if qp_page else ""
        st.session_state["selected_page"] = QUERY_PAGE_MAP.get(str(qp_page).lower(), PAGE_OPTIONS[0])

    st.session_state.setdefault("latest_prediction", None)
    st.session_state.setdefault("prediction_history", [])
    st.session_state.setdefault("selected_prediction_mode", MODE_EARLY_LABEL)
    st.session_state.setdefault("pass_threshold", 10.0)
    st.session_state.setdefault("latest_student_input", dict(DEFAULT_STUDENT_INPUT))
    st.session_state.setdefault("confirm_clear_history", False)
    st.session_state.setdefault("prediction_counter", 0)
    st.session_state.setdefault("scroll_to_result", False)
    st.session_state.setdefault("_last_rendered_page", None)


def navigate_to_page(target_page: str) -> None:
    """Callback to switch active page cleanly before widgets re-instantiate."""
    if target_page in PAGE_OPTIONS:
        st.session_state["selected_page"] = target_page


def clear_latest_prediction_callback() -> None:
    """Callback to clear only the active latest prediction while keeping history intact."""
    st.session_state["latest_prediction"] = None
    st.session_state["scroll_to_result"] = False


def request_clear_history_callback() -> None:
    """Ask user for confirmation before clearing session prediction history."""
    st.session_state["confirm_clear_history"] = True


def cancel_clear_history_callback() -> None:
    """Dismiss clear-history confirmation prompt."""
    st.session_state["confirm_clear_history"] = False


def confirm_clear_history_callback() -> None:
    """Clear all saved predictions from session prediction history."""
    st.session_state["prediction_history"] = []
    st.session_state["confirm_clear_history"] = False


def _sync_mode_from_widget() -> None:
    """Persist selected prediction mode when radio changes."""
    if "widget_prediction_mode" in st.session_state:
        st.session_state["selected_prediction_mode"] = st.session_state["widget_prediction_mode"]


def _sync_input_field(widget_key: str, field_name: str) -> None:
    """Persist updated input widget value into latest_student_input."""
    if widget_key in st.session_state:
        updated = dict(st.session_state["latest_student_input"])
        updated[field_name] = st.session_state[widget_key]
        st.session_state["latest_student_input"] = updated


def apply_styles() -> None:
    """Inject custom dashboard CSS styles."""
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_loaded_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load, validate, and clean the CSV dataset once per session."""
    raw_df, summary = load_dataset()
    cleaned_df, cleaning_report = clean_dataset(raw_df)
    summary["cleaning_report"] = cleaning_report
    return cleaned_df, summary


@st.cache_data(show_spinner=False)
def get_evaluation_artifacts() -> Dict[str, Any]:
    """Load pre-computed model evaluation JSON report without retraining."""
    return load_evaluation_report()


@st.cache_resource(show_spinner=False)
def get_cached_pipeline(scenario: str):
    """Load and cache the pre-trained Scikit-learn Pipeline once per session."""
    return load_trained_pipeline(scenario)


# ---------------------------------------------------------------------------
# Shared UI Components
# ---------------------------------------------------------------------------
def render_banner(title: str, subtitle: str) -> None:
    """Render styled page hero banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_guide(text: str) -> None:
    """Display a beginner-friendly 'What does this page show?' orientation box."""
    st.markdown(
        f'<div class="page-guide-box"><strong>What does this page show?</strong> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", variant: str = "") -> None:
    """Render a clean KPI card with beginner explanation text."""
    cls = f"kpi-card {variant}".strip()
    sub_html = f'<div class="kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Display transparent estimate-only notice."""
    st.markdown(
        f'<div class="disclaimer-box"><strong>Educational Estimate Notice:</strong> {html.escape(ESTIMATE_NOTE_TEXT)} '
        'Predictions must not be used as the sole basis for grading, placement, or permanent classification of any student.</div>',
        unsafe_allow_html=True,
    )


def show_missing_artifact_error(err: Exception) -> None:
    """Render helpful guidance when dataset CSV or trained models are missing."""
    st.error("Application Setup Incomplete")
    st.code(str(err), language="text")
    st.info(
        "To prepare the data and models:\n"
        "1. Ensure your actual CSV dataset is placed at `data/student_data.csv`.\n"
        "2. Run `python -m src.train_model` in the project root.\n"
        "3. Refresh this Streamlit page."
    )


def build_history_dataframe(
    history: List[Dict[str, Any]],
    pass_threshold: float,
) -> pd.DataFrame:
    """Convert session prediction history into a clean DataFrame aligned with current pass_threshold."""
    rows: List[Dict[str, Any]] = []
    for entry in reversed(history):
        grade = float(entry["predicted_grade"])
        interp = interpret_predicted_grade(grade, pass_threshold, entry["scenario"])
        inp = entry["inputs"]
        rows.append(
            {
                "Prediction #": entry["id"],
                "Time": entry["timestamp"],
                "Scenario": "Early (No G1/G2)" if entry["scenario"] == "early" else "Midterm (G1 & G2)",
                "Model Used": entry["model_name"],
                "Predicted G3 (/20)": round(grade, 2),
                "Pass Threshold": round(pass_threshold, 1),
                "Status": "Above Threshold" if interp["passes_threshold"] else "Needs Support",
                "Interpretation": interp["band"],
                "Study Time": int(inp.get("studytime", 2)),
                "Failures": int(inp.get("failures", 0)),
                "Absences": int(inp.get("absences", 0)),
                "G1": f"{float(inp['G1']):g}" if "G1" in inp else "—",
                "G2": f"{float(inp['G2']):g}" if "G2" in inp else "—",
                "School Support": inp.get("schoolsup"),
                "Family Support": inp.get("famsup"),
                "Higher Ed": inp.get("higher"),
                "Internet": inp.get("internet"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Page 1: Home / Dashboard
# ---------------------------------------------------------------------------
def render_dashboard_page(
    df: pd.DataFrame,
    summary: Dict[str, Any],
    eval_report: Dict[str, Any],
    pass_threshold: float,
) -> None:
    """Render Page 1: Beginner-friendly welcome, KPIs, latest prediction summary, and overview charts."""
    render_banner(
        "Smart Student Performance Prediction System",
        "A Machine Learning web application that analyzes historical student academic information and estimates final examination performance.",
    )
    render_page_guide(
        "This dashboard gives you a quick overview of the real student dataset (395 historical records), "
        "summarizes how well our Early and Midterm ML models perform, and displays your latest prediction from this session."
    )
    st.markdown(
        '<div class="workflow-strip">Recommended Flow: Home Dashboard &nbsp;→&nbsp; Student Performance Prediction &nbsp;→&nbsp; View Result &nbsp;→&nbsp; Dataset Analysis &nbsp;→&nbsp; Model Performance &nbsp;→&nbsp; About</div>',
        unsafe_allow_html=True,
    )

    early_info = eval_report["scenarios"]["early"]
    midterm_info = eval_report["scenarios"]["midterm"]
    pass_rate = float((df["G3"] >= pass_threshold).mean() * 100)
    pass_count = int((df["G3"] >= pass_threshold).sum())

    # Section D: Latest Prediction Summary (Connected Session State)
    st.subheader("Latest Prediction Summary")
    latest = st.session_state.get("latest_prediction")
    if latest:
        interp = interpret_predicted_grade(latest["predicted_grade"], pass_threshold, latest["scenario"])
        status_cls = "status-pass" if interp["passes_threshold"] else "status-support"
        scenario_label = (
            "Early Prediction (Without G1 & G2)"
            if latest["scenario"] == "early"
            else "Midterm Prediction (With G1 & G2)"
        )
        lp_col1, lp_col2 = st.columns([2.2, 1.0])
        with lp_col1:
            st.markdown(
                f"""
                <div class="section-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                        <span class="status-pill {status_cls}">{html.escape(interp['threshold_status'])}</span>
                        <span style="font-size:0.85rem;color:#475569;">Predicted at: <strong>{html.escape(latest['timestamp'])}</strong></span>
                    </div>
                    <h3 style="margin:0.4rem 0 0.25rem 0;">Latest Predicted Final Grade: {latest['predicted_grade']:.2f} / 20</h3>
                    <p style="margin:0.15rem 0;"><strong>Scenario:</strong> {html.escape(scenario_label)} &nbsp;|&nbsp; <strong>Model:</strong> {html.escape(latest['model_name'])}</p>
                    <p style="margin:0.15rem 0;color:#334155;"><strong>Interpretation:</strong> {html.escape(interp['band'])} — {html.escape(interp['summary'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with lp_col2:
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            st.button(
                "Open Prediction Page →",
                type="primary",
                width="stretch",
                key="dash_open_pred_btn",
                on_click=navigate_to_page,
                args=("Student Performance Prediction",),
            )
            st.button(
                "Compare vs Historical Data →",
                width="stretch",
                key="dash_open_analysis_btn",
                on_click=navigate_to_page,
                args=("Dataset Analysis",),
            )
    else:
        empty_c1, empty_c2 = st.columns([2.3, 1.0])
        with empty_c1:
            st.info(
                "No student prediction has been generated yet. Visit **Student Performance Prediction** to get started."
            )
        with empty_c2:
            st.button(
                "Go to Student Performance Prediction →",
                type="primary",
                width="stretch",
                key="dash_start_pred_btn",
                on_click=navigate_to_page,
                args=("Student Performance Prediction",),
            )

    # Section B & E: Dataset Overview Cards + Clear Explanations
    st.subheader("Dataset & Model Overview")
    r1 = st.columns(4)
    with r1[0]:
        render_kpi_card(
            "Total Student Records",
            f"{summary['total_records']}",
            "Historical student profiles loaded from student_data.csv.",
        )
    with r1[1]:
        render_kpi_card(
            "Dataset Columns",
            f"{summary['total_columns']}",
            f"1 target (G3); models use {len(early_info['all_features'])} Early / {len(midterm_info['all_features'])} Midterm features.",
        )
    with r1[2]:
        render_kpi_card(
            "Average G3 Grade",
            f"{summary['g3_stats']['mean']:.2f} / 20",
            "Mean final examination score across all 395 students.",
            variant="teal",
        )
    with r1[3]:
        render_kpi_card(
            "Median G3 Grade",
            f"{summary['g3_stats']['median']:.1f} / 20",
            "Middle final score: half of students scored at or above this.",
            variant="teal",
        )

    r2 = st.columns(3)
    with r2[0]:
        render_kpi_card(
            f"Configured Pass Rate (>= {pass_threshold:.1f})",
            f"{pass_rate:.1f}%",
            f"{pass_count} of {len(df)} students meet the current sidebar threshold.",
            variant="amber",
        )
    with r2[1]:
        render_kpi_card(
            "Best Early Prediction Model",
            early_info["best_model"],
            f"Forecasts before G1/G2 exams (Test MAE: ±{early_info['best_test_metrics']['MAE']:.2f} pts).",
            variant="amber",
        )
    with r2[2]:
        render_kpi_card(
            "Best Midterm Prediction Model",
            midterm_info["best_model"],
            f"Forecasts after G1 & G2 exams (Test MAE: ±{midterm_info['best_test_metrics']['MAE']:.2f} pts).",
            variant="teal",
        )

    st.markdown(
        """
        <div class="section-card">
            <h3>Columns vs Target vs Selected Model Inputs</h3>
            <p>The raw dataset contains <strong>33 columns</strong>, where <strong>G3</strong> (final grade, 0–20) is the <strong>target variable</strong> we estimate—never an input.
            To respect fairness and privacy, sensitive demographic, family, romantic, and alcohol columns are excluded by default.
            <strong>Model A (Early)</strong> uses <strong>10 educational features</strong> (study time, failures, travel time, absences, and 6 support indicators),
            while <strong>Model B (Midterm)</strong> adds <strong>G1 and G2</strong> (<strong>12 features total</strong>).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Section C: Performance Visualizations
    st.subheader("Key Performance Visualizations")
    v1_l, v1_r = st.columns(2)
    with v1_l:
        st.plotly_chart(plot_grade_distribution(df, pass_threshold=pass_threshold), width="stretch", theme=None)
        st.caption("Shows how actual final grades (G3) are distributed from 0 to 20 relative to the configured pass threshold.")
    with v1_r:
        st.plotly_chart(plot_performance_band_counts(df, pass_threshold=pass_threshold), width="stretch", theme=None)
        st.caption("Groups students into supportive grade bands based on your current sidebar pass threshold.")

    v2_l, v2_r = st.columns(2)
    with v2_l:
        st.plotly_chart(plot_average_g1_g2_g3_comparison(df), width="stretch", theme=None)
        st.caption("Compares average and median scores across Period 1 (G1), Period 2 (G2), and the Final Exam (G3).")
    with v2_r:
        st.plotly_chart(plot_studytime_vs_g3(df), width="stretch", theme=None)
        st.caption("Compares final grade distributions across weekly study-time levels (observed pattern, not proof of causation).")

    st.plotly_chart(plot_absences_vs_g3(df, pass_threshold=pass_threshold), width="stretch", theme=None)
    st.caption("Displays student absences alongside final grades. Note: 38 zero-G3 records occur at 0 recorded absences (e.g., exam non-completion).")

    render_disclaimer()


# ---------------------------------------------------------------------------
# Page 2: Student Performance Prediction
# ---------------------------------------------------------------------------
def _restore_prediction_widgets_from_state() -> None:
    """Restore Page 2 widget state from persisted session values before mounting widgets."""
    arriving_on_prediction = (
        st.session_state.get("_last_rendered_page") != "Student Performance Prediction"
    )
    if arriving_on_prediction or "widget_prediction_mode" not in st.session_state:
        st.session_state["widget_prediction_mode"] = st.session_state["selected_prediction_mode"]

    saved_inputs = st.session_state["latest_student_input"]
    for w_key, field in WIDGET_TO_FIELD_MAP.items():
        if arriving_on_prediction or w_key not in st.session_state:
            st.session_state[w_key] = saved_inputs[field]


def render_prediction_page(
    eval_report: Dict[str, Any],
    pass_threshold: float,
) -> None:
    """Render Page 2: Side-by-side prediction form, live gauge/guidance, and session history."""
    render_banner(
        "Student Performance Prediction",
        "Select a prediction stage, enter student details on the left, and click Predict Final Performance to inspect the estimate and study advice.",
    )
    render_page_guide(
        "Use this page to estimate a single student's expected final grade (0–20). "
        "Your latest prediction and session prediction history stay saved as you browse other pages."
    )

    _restore_prediction_widgets_from_state()

    scenario_choice = st.radio(
        "Select Prediction Mode",
        options=[MODE_EARLY_LABEL, MODE_MIDTERM_LABEL],
        horizontal=True,
        key="widget_prediction_mode",
        on_change=_sync_mode_from_widget,
        help="Early Prediction excludes prior exam grades (G1, G2). Midterm Prediction should be used only after Period 1 and Period 2 exams are completed.",
    )
    scenario_key = "early" if scenario_choice == MODE_EARLY_LABEL else "midterm"

    if scenario_key == "early":
        st.info(
            "**Early Prediction (Model A):** Uses only study habits, failures, attendance, educational support, and study environment (no G1 or G2). "
            f"Typical held-out test error (MAE): ±{eval_report['scenarios']['early']['best_test_metrics']['MAE']:.2f} grade points."
        )
    else:
        st.info(
            "**Midterm Prediction (Model B):** Intended for use **after Period 1 (G1) and Period 2 (G2) exams** are graded. "
            f"Typical held-out test error (MAE): ±{eval_report['scenarios']['midterm']['best_test_metrics']['MAE']:.2f} grade points."
        )

    form_col, result_col = st.columns([1.0, 1.15], gap="large")

    with form_col:
        st.markdown("### Student Input Profile")
        with st.container(border=True):
            st.markdown("#### 1. Academic Information")
            a1, a2 = st.columns(2)
            with a1:
                studytime_opts = FEATURE_METADATA["studytime"]["options"]
                studytime = st.selectbox(
                    "Weekly Study Time",
                    options=list(studytime_opts.keys()),
                    format_func=lambda k: studytime_opts[k],
                    key="widget_studytime",
                    on_change=_sync_input_field,
                    args=("widget_studytime", "studytime"),
                    help="Average hours per week spent studying outside class.",
                )
            with a2:
                failures = st.number_input(
                    "Previous Academic Failures",
                    min_value=0,
                    max_value=3,
                    step=1,
                    key="widget_failures",
                    on_change=_sync_input_field,
                    args=("widget_failures", "failures"),
                    help="Number of past failed classes (0 to 3; 3 indicates 3 or more).",
                )

            if scenario_key == "midterm":
                g_col1, g_col2 = st.columns(2)
                with g_col1:
                    g1 = st.slider(
                        "First-Period Grade (G1 / 20)",
                        min_value=0,
                        max_value=20,
                        step=1,
                        key="widget_g1",
                        on_change=_sync_input_field,
                        args=("widget_g1", "G1"),
                        help="Official score in the first grading period (0–20).",
                    )
                with g_col2:
                    g2 = st.slider(
                        "Second-Period Grade (G2 / 20)",
                        min_value=0,
                        max_value=20,
                        step=1,
                        key="widget_g2",
                        on_change=_sync_input_field,
                        args=("widget_g2", "G2"),
                        help="Official score in the second grading period (0–20).",
                    )
            else:
                g1, g2 = None, None

            st.markdown("#### 2. Attendance Information")
            absences = st.number_input(
                "Number of School Absences",
                min_value=0,
                max_value=93,
                step=1,
                key="widget_absences",
                on_change=_sync_input_field,
                args=("widget_absences", "absences"),
                help="Total missed school classes (0–93). Regular attendance supports continuity.",
            )

            st.markdown("#### 3. Educational Support")
            c1, c2 = st.columns(2)
            with c1:
                schoolsup = st.selectbox(
                    "Extra School Support",
                    options=["no", "yes"],
                    format_func=lambda v: "Yes — Receives school support" if v == "yes" else "No — No school support",
                    key="widget_schoolsup",
                    on_change=_sync_input_field,
                    args=("widget_schoolsup", "schoolsup"),
                    help="Extra institutional educational support or tutoring provided by school.",
                )
                paid = st.selectbox(
                    "Paid Additional Classes",
                    options=["no", "yes"],
                    format_func=lambda v: "Yes — Attends paid classes" if v == "yes" else "No — No paid classes",
                    key="widget_paid",
                    on_change=_sync_input_field,
                    args=("widget_paid", "paid"),
                    help="Participation in extra paid tutoring classes in the subject.",
                )
                higher = st.selectbox(
                    "Desire for Higher Education",
                    options=["yes", "no"],
                    format_func=lambda v: "Yes — Plans higher education" if v == "yes" else "No — Unsure / No plan",
                    key="widget_higher",
                    on_change=_sync_input_field,
                    args=("widget_higher", "higher"),
                    help="Whether the student aims to pursue higher education after school.",
                )
            with c2:
                famsup = st.selectbox(
                    "Family Educational Support",
                    options=["yes", "no"],
                    format_func=lambda v: "Yes — Family support available" if v == "yes" else "No — Limited support",
                    key="widget_famsup",
                    on_change=_sync_input_field,
                    args=("widget_famsup", "famsup"),
                    help="Availability of study encouragement or academic help at home.",
                )
                activities = st.selectbox(
                    "Extra-Curricular Activities",
                    options=["yes", "no"],
                    format_func=lambda v: "Yes — Participates" if v == "yes" else "No — None",
                    key="widget_activities",
                    on_change=_sync_input_field,
                    args=("widget_activities", "activities"),
                    help="Participation in structured school clubs, arts, or athletics.",
                )
                internet = st.selectbox(
                    "Home Internet Access",
                    options=["yes", "no"],
                    format_func=lambda v: "Yes — Internet available" if v == "yes" else "No — Not available",
                    key="widget_internet",
                    on_change=_sync_input_field,
                    args=("widget_internet", "internet"),
                    help="Access to internet at home for study resources and assignments.",
                )

            st.markdown("#### 4. Study Environment")
            travel_opts = FEATURE_METADATA["traveltime"]["options"]
            traveltime = st.selectbox(
                "Home-to-School Travel Time",
                options=list(travel_opts.keys()),
                format_func=lambda k: travel_opts[k],
                key="widget_traveltime",
                on_change=_sync_input_field,
                args=("widget_traveltime", "traveltime"),
                help="Daily one-way commute time; longer travel can leave less evening time for study.",
            )

            st.caption(
                f"Active Global Pass Threshold: **{pass_threshold:.1f} / 20** (adjustable in the left sidebar; "
                "this is a configurable reference, not a universal institutional rule)."
            )

            btn_c1, btn_c2 = st.columns([2.0, 1.0])
            with btn_c1:
                predict_clicked = st.button(
                    "Predict Final Performance",
                    type="primary",
                    width="stretch",
                    key="predict_submit_btn",
                )
            with btn_c2:
                st.button(
                    "Clear Prediction",
                    width="stretch",
                    key="clear_prediction_btn",
                    disabled=st.session_state["latest_prediction"] is None,
                    on_click=clear_latest_prediction_callback,
                    help="Clears the current displayed prediction while preserving session history.",
                )

    student_payload: Dict[str, Any] = {
        "studytime": studytime,
        "failures": failures,
        "traveltime": traveltime,
        "absences": absences,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "higher": higher,
        "internet": internet,
    }
    if scenario_key == "midterm":
        student_payload["G1"] = g1
        student_payload["G2"] = g2

    # Save current form inputs into latest_student_input (preserving G1/G2 cleanly when in Early mode)
    persisted_input = dict(st.session_state["latest_student_input"])
    persisted_input.update(student_payload)
    st.session_state["latest_student_input"] = persisted_input

    if predict_clicked:
        try:
            pipeline = get_cached_pipeline(scenario_key)
            result = predict_student_performance(
                student_payload,
                scenario=scenario_key,
                pass_threshold=pass_threshold,
                pipeline=pipeline,
                eval_report=eval_report,
            )
            st.session_state["prediction_counter"] += 1
            pred_id = st.session_state["prediction_counter"]
            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            latest_record: Dict[str, Any] = {
                "id": pred_id,
                "timestamp": timestamp_str,
                "scenario": scenario_key,
                "model_name": result["model_name"],
                "predicted_grade": result["predicted_grade"],
                "model_test_mae": result["model_test_mae"],
                "model_test_rmse": result["model_test_rmse"],
                "inputs": dict(result["validated_inputs"]),
                "associated_factors": result["associated_factors"],
            }
            st.session_state["latest_prediction"] = latest_record
            # Append ONLY on explicit button click to prevent duplicates on ordinary reruns
            st.session_state["prediction_history"].append(latest_record)
            st.session_state["scroll_to_result"] = True
            st.toast(
                f"Prediction #{pred_id} saved: {result['predicted_grade']:.2f} / 20 ({result['model_name']})",
                icon="🎓",
            )
        except (InputValidationError, ModelNotFoundError) as exc:
            with result_col:
                st.error(f"Prediction could not be completed: {exc}")

    with result_col:
        st.markdown("### Prediction Result & Academic Guidance")
        st.session_state["scroll_to_result"] = False

        latest = st.session_state.get("latest_prediction")
        if not latest:
            st.markdown(
                """
                <div class="section-card">
                    <h3>Ready to Predict</h3>
                    <p>Fill in the student's details on the left and click <strong>Predict Final Performance</strong>.</p>
                    <p>Your result will stay available as you switch across the Dashboard, Dataset Analysis, Model Performance, and About pages.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_disclaimer()
        else:
            saved_scenario = latest["scenario"]
            saved_inputs = latest["inputs"]
            if saved_scenario != scenario_key or saved_inputs != student_payload:
                st.warning(
                    "Displayed estimate reflects your most recent submitted prediction. "
                    "Click **Predict Final Performance** to recalculate for your updated inputs."
                )

            interp = interpret_predicted_grade(latest["predicted_grade"], pass_threshold, saved_scenario)
            recs = generate_study_recommendations(
                saved_inputs,
                latest["predicted_grade"],
                pass_threshold,
                saved_scenario,
            )
            status_cls = "status-pass" if interp["passes_threshold"] else "status-support"
            scenario_badge = (
                "Early Prediction (Model A — No G1/G2)"
                if saved_scenario == "early"
                else "Midterm Prediction (Model B — With G1 & G2)"
            )

            st.markdown(
                f"""
                <div class="section-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                        <span class="status-pill {status_cls}">{html.escape(interp['threshold_status'])}</span>
                        <span style="font-size:0.83rem;font-weight:600;color:#475569;">#{latest['id']} • {html.escape(latest['timestamp'])}</span>
                    </div>
                    <h2 style="margin:0.35rem 0 0.2rem 0;color:#1E3A5F;">Predicted Final Grade: {latest['predicted_grade']:.2f} / 20</h2>
                    <p style="margin:0.15rem 0;"><strong>Scenario:</strong> {html.escape(scenario_badge)} &nbsp;|&nbsp; <strong>Model:</strong> {html.escape(latest['model_name'])}</p>
                    <p style="margin:0.15rem 0;"><strong>Pass Threshold:</strong> {pass_threshold:.1f} / 20 &nbsp;|&nbsp; <strong>Typical Test MAE:</strong> ±{latest['model_test_mae']:.2f} pts</p>
                    <p style="margin:0.25rem 0 0 0;color:#334155;"><strong>{html.escape(interp['band'])}:</strong> {html.escape(interp['summary'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.plotly_chart(
                plot_prediction_gauge(latest["predicted_grade"], pass_threshold=pass_threshold),
                width="stretch",
                theme=None,
            )

            st.info(ESTIMATE_NOTE_TEXT)

            tab_recs, tab_factors = st.tabs(
                [
                    f"Supportive Recommendations ({len(recs)})",
                    f"Associated Factors ({len(latest['associated_factors'])})",
                ]
            )
            with tab_recs:
                st.caption("Practical suggestions based on the student's actual entered profile (non-causal).")
                for rec in recs:
                    pri = rec["priority"].lower()
                    st.markdown(
                        f"""
                        <div class="rec-card {html.escape(pri)}">
                            <div class="rec-meta">{html.escape(rec['category'])} • Priority: {html.escape(rec['priority'])}</div>
                            <div class="rec-title">{html.escape(rec['title'])}</div>
                            <div class="rec-body">{html.escape(rec['advice'])}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with tab_factors:
                st.caption(
                    "Observed historical patterns associated with similar profiles — these do not prove causation."
                )
                for item in latest["associated_factors"]:
                    st.markdown(
                        f"""
                        <div class="section-card">
                            <strong>{html.escape(item['factor'])}</strong><br/>
                            <span style="color:#0D9488;font-weight:600;font-size:0.86rem;">{html.escape(item['association'])}</span><br/>
                            <span style="font-size:0.9rem;color:#334155;">{html.escape(item['detail'])}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Session Prediction History Section
    st.divider()
    st.subheader("Session Prediction History")
    history = st.session_state.get("prediction_history", [])
    if not history:
        st.info("No predictions recorded in this session yet. Submit a prediction above to build your session history.")
        return

    hist_df = build_history_dataframe(history, pass_threshold)
    st.caption(
        f"Showing **{len(hist_df)}** prediction(s) generated during this browser session. "
        f"Status reflects the current global pass threshold (**{pass_threshold:.1f} / 20**)."
    )
    st.dataframe(hist_df, hide_index=True, width="stretch")

    h_btn1, h_btn2, _ = st.columns([1.2, 1.2, 2.0])
    with h_btn1:
        st.download_button(
            label="Download Prediction History (CSV)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="student_prediction_history.csv",
            mime="text/csv",
            width="stretch",
            key="download_history_csv_btn",
        )
    with h_btn2:
        st.button(
            "Clear History",
            width="stretch",
            key="request_clear_history_btn",
            on_click=request_clear_history_callback,
        )

    if st.session_state.get("confirm_clear_history"):
        st.warning("Are you sure you want to clear all predictions from your session history?")
        c_yes, c_no, _ = st.columns([1.0, 1.0, 3.0])
        with c_yes:
            st.button(
                "Confirm Clear History",
                type="primary",
                width="stretch",
                key="confirm_clear_history_btn",
                on_click=confirm_clear_history_callback,
            )
        with c_no:
            st.button(
                "Cancel",
                width="stretch",
                key="cancel_clear_history_btn",
                on_click=cancel_clear_history_callback,
            )


# ---------------------------------------------------------------------------
# Page 3: Dataset Analysis
# ---------------------------------------------------------------------------
def render_dataset_analysis_page(
    df: pd.DataFrame,
    summary: Dict[str, Any],
    pass_threshold: float,
) -> None:
    """Render Page 3: Interactive exploration of historical CSV data & individual comparison."""
    render_banner(
        "Explore Student Data and Academic Patterns",
        "This page analyzes all historical students from the original CSV dataset. It helps us understand academic patterns and relationships between student characteristics and final grades. It is different from predicting an individual student's performance.",
    )
    render_page_guide(
        "Filter the real 395 historical student records below to inspect grade patterns, correlations, "
        "and how your latest individual ML prediction compares against historical students."
    )

    # Interactive Filters (Part 4 B)
    st.subheader("Interactive Dataset Filters")
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            study_options = sorted(df["studytime"].dropna().astype(int).unique().tolist())
            selected_study = st.multiselect(
                "Study Time Level",
                options=study_options,
                default=study_options,
                format_func=lambda k: FEATURE_METADATA["studytime"]["options"].get(k, str(k)),
                key="da_filter_studytime",
                help="Filter historical students by weekly study-time level.",
            )
        with f2:
            failure_options = sorted(df["failures"].dropna().astype(int).unique().tolist())
            selected_failures = st.multiselect(
                "Previous Failures",
                options=failure_options,
                default=failure_options,
                format_func=lambda k: f"{k} failure(s)",
                key="da_filter_failures",
                help="Filter by number of past academic failures.",
            )
        with f3:
            max_abs = int(df["absences"].max())
            abs_range = st.slider(
                "Absences Range",
                min_value=0,
                max_value=max_abs,
                value=(0, max_abs),
                key="da_filter_absences",
                help="Filter students by recorded class absence count.",
            )
        with f4:
            support_filter = st.selectbox(
                "Educational Support Filter",
                options=[
                    "All Students",
                    "Has School Support (schoolsup = yes)",
                    "No School Support (schoolsup = no)",
                    "Has Family Support (famsup = yes)",
                    "No Family Support (famsup = no)",
                    "Any Support (schoolsup or famsup = yes)",
                ],
                key="da_filter_support",
                help="Filter by institutional or family educational support.",
            )

    filtered_df = df.copy()
    if selected_study:
        filtered_df = filtered_df[filtered_df["studytime"].isin(selected_study)]
    else:
        filtered_df = filtered_df.iloc[0:0]

    if selected_failures:
        filtered_df = filtered_df[filtered_df["failures"].isin(selected_failures)]
    else:
        filtered_df = filtered_df.iloc[0:0]

    filtered_df = filtered_df[
        (filtered_df["absences"] >= abs_range[0]) & (filtered_df["absences"] <= abs_range[1])
    ]

    if support_filter == "Has School Support (schoolsup = yes)":
        filtered_df = filtered_df[filtered_df["schoolsup"] == "yes"]
    elif support_filter == "No School Support (schoolsup = no)":
        filtered_df = filtered_df[filtered_df["schoolsup"] == "no"]
    elif support_filter == "Has Family Support (famsup = yes)":
        filtered_df = filtered_df[filtered_df["famsup"] == "yes"]
    elif support_filter == "No Family Support (famsup = no)":
        filtered_df = filtered_df[filtered_df["famsup"] == "no"]
    elif support_filter == "Any Support (schoolsup or famsup = yes)":
        filtered_df = filtered_df[(filtered_df["schoolsup"] == "yes") | (filtered_df["famsup"] == "yes")]

    # Part 4 A: Dataset Overview Metrics
    st.subheader("Filtered Dataset Overview")
    ov = st.columns(6)
    with ov[0]:
        render_kpi_card("Matching Records", f"{len(filtered_df)} / {len(df)}", "Filtered student rows")
    with ov[1]:
        render_kpi_card("Columns", f"{summary['total_columns']}", "Original CSV schema")
    with ov[2]:
        render_kpi_card("Missing Values", f"{int(filtered_df.isna().sum().sum())}", "Within filtered subset")
    with ov[3]:
        render_kpi_card("Duplicate Rows", f"{int(filtered_df.duplicated().sum())}", "Exact duplicates")
    with ov[4]:
        mean_val = f"{filtered_df['G3'].mean():.2f} / 20" if len(filtered_df) else "N/A"
        render_kpi_card("Mean G3", mean_val, "Average final grade", variant="teal")
    with ov[5]:
        minmax_val = (
            f"{filtered_df['G3'].min():.0f} – {filtered_df['G3'].max():.0f}" if len(filtered_df) else "N/A"
        )
        render_kpi_card("Min – Max G3", minmax_val, "Grade range observed", variant="amber")

    if filtered_df.empty:
        st.warning("No historical student records match the current filter combination. Widen one or more filters above.")
    else:
        # Part 4 C & D: All 7 Charts with Clear Interpretations
        r1_l, r1_r = st.columns(2)
        with r1_l:
            st.plotly_chart(plot_grade_distribution(filtered_df, pass_threshold=pass_threshold), width="stretch", theme=None)
            st.markdown(
                f'<div class="caption-note"><strong>Interpretation:</strong> In the selected subset, '
                f'{int((filtered_df["G3"] >= pass_threshold).sum())} of {len(filtered_df)} students '
                f'({(filtered_df["G3"] >= pass_threshold).mean() * 100:.1f}%) scored at or above the {pass_threshold:.1f}/20 pass threshold.</div>',
                unsafe_allow_html=True,
            )
        with r1_r:
            st.plotly_chart(plot_studytime_vs_g3(filtered_df), width="stretch", theme=None)
            st.markdown(
                '<div class="caption-note"><strong>Interpretation:</strong> Students in different study-time groups show different final-grade distributions. '
                'This is an observed association, not proof of causation.</div>',
                unsafe_allow_html=True,
            )

        r2_l, r2_r = st.columns(2)
        with r2_l:
            st.plotly_chart(plot_absences_vs_g3(filtered_df, pass_threshold=pass_threshold), width="stretch", theme=None)
            st.markdown(
                '<div class="caption-note"><strong>Interpretation:</strong> Tracks attendance against final scores. '
                'Notice that zero-grade (G3 = 0) outliers in the original dataset mostly occur at 0 recorded absences, while extreme absences tend to coincide with mid-to-lower grades.</div>',
                unsafe_allow_html=True,
            )
        with r2_r:
            st.plotly_chart(plot_failures_vs_g3(filtered_df), width="stretch", theme=None)
            st.markdown(
                '<div class="caption-note"><strong>Interpretation:</strong> Students with past academic failures show lower median final grades than students with zero prior failures. '
                'This highlights historical association rather than destiny or causation.</div>',
                unsafe_allow_html=True,
            )

        r3_l, r3_r = st.columns(2)
        with r3_l:
            st.plotly_chart(plot_g1_g2_g3_comparison(filtered_df), width="stretch", theme=None)
            st.markdown(
                '<div class="caption-note"><strong>Interpretation:</strong> Period 1 (G1) and Period 2 (G2) exam distributions closely track Final Grade (G3), '
                'explaining why Midterm models achieve much lower prediction error once G1 and G2 are available.</div>',
                unsafe_allow_html=True,
            )
        with r3_r:
            st.plotly_chart(plot_correlation_heatmap(filtered_df), width="stretch", theme=None)
            st.markdown(
                '<div class="caption-note"><strong>Interpretation:</strong> Displays Pearson correlations between numeric educational inputs and grades. '
                'G1 and G2 correlate strongly with G3, whereas past failures correlate negatively. Correlation never proves causation.</div>',
                unsafe_allow_html=True,
            )

        st.subheader("Educational Support vs Final Grade")
        sup_col1, sup_col2 = st.columns([1.15, 1.0])
        with sup_col1:
            st.plotly_chart(plot_all_support_overview(filtered_df, EARLY_CATEGORICAL_FEATURES), width="stretch", theme=None)
        with sup_col2:
            selected_support = st.selectbox(
                "Inspect Support Variable",
                options=EARLY_CATEGORICAL_FEATURES,
                format_func=lambda c: f"{FEATURE_METADATA[c]['label']} ({c})",
                key="da_inspect_support",
            )
            st.plotly_chart(
                plot_support_comparison(
                    filtered_df,
                    selected_support,
                    f"{FEATURE_METADATA[selected_support]['label']} vs Final Grade (G3)",
                ),
                width="stretch",
                theme=None,
            )
        st.markdown(
            '<div class="caption-note"><strong>Interpretation:</strong> Compares final grades across educational support indicators. '
            'For example, students receiving remedial school support (schoolsup = yes) may have lower historical averages because struggling learners are enrolled into support programs.</div>',
            unsafe_allow_html=True,
        )

    # Part 4 E: MY LATEST PREDICTION VS HISTORICAL STUDENTS
    st.divider()
    st.subheader("MY LATEST PREDICTION VS HISTORICAL STUDENTS")
    latest = st.session_state.get("latest_prediction")
    if not latest:
        st.info("Generate a student prediction first to see your individual comparison with historical students.")
        return

    pred_grade = float(latest["predicted_grade"])
    hist_mean_g3 = float(df["G3"].mean())
    diff_g3 = pred_grade - hist_mean_g3
    inp = latest["inputs"]

    st.caption(
        "**Note:** The score below is an **estimated individual prediction** from the ML pipeline, "
        "compared against **actual historical examination grades (G3)** from the original 395-student dataset (which remains completely unaltered)."
    )

    c_cols = st.columns(6)
    with c_cols[0]:
        render_kpi_card("Latest Predicted G3 (Estimate)", f"{pred_grade:.2f} / 20", f"Scenario: {latest['scenario'].title()}", variant="teal")
    with c_cols[1]:
        render_kpi_card("Historical Average G3", f"{hist_mean_g3:.2f} / 20", "Actual CSV mean (395 students)")
    with c_cols[2]:
        sign = "+" if diff_g3 >= 0 else ""
        render_kpi_card("Difference vs Average", f"{sign}{diff_g3:.2f} pts", "Estimate minus historical mean", variant="amber")
    with c_cols[3]:
        render_kpi_card(
            "Student Study Time",
            f"Level {int(inp['studytime'])} / 4",
            f"Dataset mean: {df['studytime'].mean():.2f} / 4",
        )
    with c_cols[4]:
        abs_pct = float((df["absences"] <= inp["absences"]).mean() * 100)
        render_kpi_card(
            "Student Absences",
            f"{int(inp['absences'])} classes",
            f"Hist. mean: {df['absences'].mean():.1f} ({abs_pct:.0f}th pct)",
        )
    with c_cols[5]:
        render_kpi_card(
            "Student Past Failures",
            f"{int(inp['failures'])}",
            f"Hist. mean: {df['failures'].mean():.2f} | 0 failures: {(df['failures'] == 0).mean()*100:.0f}%",
        )

    st.plotly_chart(
        plot_prediction_vs_historical(df, pred_grade, inp, pass_threshold=pass_threshold),
        width="stretch",
        theme=None,
    )


# ---------------------------------------------------------------------------
# Page 4: Model Performance
# ---------------------------------------------------------------------------
def render_model_performance_page(
    eval_report: Dict[str, Any],
    pass_threshold: float,
) -> None:
    """Render Page 4: Interactive evaluation, comparison, residuals, and explanations."""
    render_banner(
        "Machine Learning Model Evaluation and Comparison",
        "This page evaluates the quality of the trained Machine Learning models using held-out test records. The metrics measure model performance, not the predicted score of an individual student.",
    )
    render_page_guide(
        "Select a prediction scenario, choose any of the 5 trained algorithms, and pick evaluation metrics "
        "to inspect real cross-validation scores, held-out test errors, residuals, and feature importance."
    )

    early = eval_report["scenarios"]["early"]
    midterm = eval_report["scenarios"]["midterm"]

    # Interactive Selectors (Part 5 A, B, C)
    def _sync_mp_winner_on_scenario_change() -> None:
        sel = st.session_state.get("mp_scenario_selector", "Early Prediction")
        k = "early" if str(sel).startswith("Early") else "midterm"
        st.session_state["mp_algo_selector"] = eval_report["scenarios"][k]["best_model"]

    with st.container(border=True):
        s_col1, s_col2, s_col3 = st.columns([1.0, 1.15, 1.15])
        with s_col1:
            selected_scenario_label = st.radio(
                "Prediction Scenario",
                options=["Early Prediction", "Midterm Prediction"],
                key="mp_scenario_selector",
                on_change=_sync_mp_winner_on_scenario_change,
                help="Compare models trained without G1/G2 (Early) vs with G1 & G2 (Midterm).",
            )
            sc_key = "early" if selected_scenario_label.startswith("Early") else "midterm"
            sc_data = eval_report["scenarios"][sc_key]
            algo_names = [row["model"] for row in sc_data["model_comparison"]]

        with s_col2:
            if "mp_algo_selector" not in st.session_state or st.session_state["mp_algo_selector"] not in algo_names:
                st.session_state["mp_algo_selector"] = sc_data["best_model"]
            selected_algo = st.selectbox(
                "Algorithm to Inspect",
                options=algo_names,
                key="mp_algo_selector",
                help="Inspect test predictions, residuals, and feature importance for any algorithm.",
            )

        with s_col3:
            selected_metrics = st.multiselect(
                "Evaluation Metrics",
                options=["MAE", "MSE", "RMSE", "R²"],
                default=["MAE", "RMSE", "R²"],
                key="mp_metrics_selector",
                help="Choose which metrics appear in the comparison table and chart.",
            )
            if not selected_metrics:
                selected_metrics = ["MAE", "RMSE", "R²"]

    algo_row = next(r for r in sc_data["model_comparison"] if r["model"] == selected_algo)
    baseline_row = next(r for r in sc_data["model_comparison"] if r["is_baseline"])

    # Part 5 H: Selected Algorithm's Actual Evaluation Values + Baseline Comparison
    st.subheader(f"Selected Model Evaluation: {selected_algo} ({selected_scenario_label})")
    is_winner = selected_algo == sc_data["best_model"]
    if is_winner:
        st.success(
            f"**CV-Selected Winner for {selected_scenario_label}:** {selected_algo} was selected strictly via "
            f"**{sc_data['selection_criterion']}** (5-Fold CV R² = {algo_row['cv_r2']:.4f}, Test RMSE = {algo_row['test_rmse']:.4f})."
        )
    elif algo_row["is_baseline"]:
        st.info(
            "The **Dummy Regressor** always predicts the training-set average grade and serves as a baseline benchmark "
            "to confirm that real ML algorithms learn genuine signal."
        )
    else:
        st.info(
            f"Inspecting **{selected_algo}** on the held-out test set ({sc_data['test_samples']} students). "
            f"The CV-selected overall winner for {selected_scenario_label} is **{sc_data['best_model']}**."
        )

    k_cols = st.columns(5)
    with k_cols[0]:
        render_kpi_card("Test MAE", f"{algo_row['test_mae']:.4f}", f"5-Fold CV: {algo_row['cv_mae']:.4f}")
    with k_cols[1]:
        render_kpi_card("Test MSE", f"{algo_row['test_mse']:.4f}", f"5-Fold CV: {algo_row['cv_mse']:.4f}")
    with k_cols[2]:
        render_kpi_card("Test RMSE", f"{algo_row['test_rmse']:.4f}", f"5-Fold CV: {algo_row['cv_rmse']:.4f}", variant="amber")
    with k_cols[3]:
        render_kpi_card("Test R²", f"{algo_row['test_r2']:.4f}", f"5-Fold CV: {algo_row['cv_r2']:.4f}", variant="teal")
    with k_cols[4]:
        rmse_gain = baseline_row["test_rmse"] - algo_row["test_rmse"]
        render_kpi_card(
            "RMSE vs Baseline",
            f"{rmse_gain:+.4f}",
            f"Dummy Baseline RMSE: {baseline_row['test_rmse']:.4f}",
            variant="teal" if rmse_gain > 0 else "amber",
        )

    # Part 5 D: Model Comparison Table
    st.subheader(f"All 5 Algorithms — {selected_scenario_label} Comparison Table")
    metric_col_map = {
        "MAE": ("cv_mae", "CV MAE", "test_mae", "Test MAE"),
        "MSE": ("cv_mse", "CV MSE", "test_mse", "Test MSE"),
        "RMSE": ("cv_rmse", "CV RMSE", "test_rmse", "Test RMSE"),
        "R²": ("cv_r2", "CV R²", "test_r2", "Test R²"),
    }
    table_rows = []
    for row in sc_data["model_comparison"]:
        item: Dict[str, Any] = {
            "Algorithm": row["model"] + (" ★ (CV Best)" if row["model"] == sc_data["best_model"] else ""),
        }
        for m in selected_metrics:
            cv_k, cv_lbl, t_k, t_lbl = metric_col_map[m]
            item[cv_lbl] = row[cv_k]
            item[t_lbl] = row[t_k]
        table_rows.append(item)
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    # Part 5 E, F, G: Interactive Evaluation Visualizations
    actual_g3 = sc_data["test_predictions"]["actual_g3"]
    selected_preds = sc_data["test_predictions"]["by_model"][selected_algo]
    selected_residuals = [round(float(a - p), 4) for a, p in zip(actual_g3, selected_preds)]

    p_l, p_r = st.columns(2)
    with p_l:
        st.plotly_chart(
            plot_actual_vs_predicted(actual_g3, selected_preds, selected_algo, pass_threshold=pass_threshold),
            width="stretch",
            theme=None,
        )
        st.caption(
            "Points closer to the red dashed y = x diagonal indicate more accurate test-set predictions. "
            f"Dotted crosshairs mark the global pass threshold ({pass_threshold:.1f}/20)."
        )
    with p_r:
        st.plotly_chart(
            plot_residual_analysis(selected_preds, selected_residuals, selected_algo),
            width="stretch",
            theme=None,
        )
        st.caption(
            "**Residuals represent Actual Grade minus Predicted Grade (Actual G3 − Predicted G3).** "
            "Values near 0 indicate accurate estimates; negative residuals mean the model predicted higher than the actual grade."
        )

    c_l, c_r = st.columns(2)
    with c_l:
        st.plotly_chart(
            plot_selected_metrics_comparison(
                sc_data["model_comparison"],
                selected_metrics,
                selected_scenario_label,
                selected_algo,
            ),
            width="stretch",
            theme=None,
        )
    with c_r:
        cv_focus_metric = st.selectbox(
            "Cross-Validation Comparison Metric",
            options=selected_metrics,
            key="mp_cv_metric_selector",
        )
        st.plotly_chart(
            plot_cv_score_comparison(sc_data["model_comparison"], cv_focus_metric, selected_scenario_label),
            width="stretch",
            theme=None,
        )

    f_l, f_r = st.columns(2)
    with f_l:
        perm_by_model = sc_data.get("permutation_importance_by_model", {})
        if algo_row["is_baseline"]:
            st.info(
                "**Feature Importance:** The Dummy Regressor predicts the training-set mean regardless of input features, "
                "so feature importance is not applicable. Select Linear, Ridge, Random Forest, or Gradient Boosting above to view permutation importance."
            )
        elif selected_algo in perm_by_model:
            st.plotly_chart(
                plot_permutation_importance(perm_by_model[selected_algo], selected_algo),
                width="stretch",
                theme=None,
            )
        else:
            st.plotly_chart(
                plot_permutation_importance(sc_data["permutation_importance"], sc_data["best_model"]),
                width="stretch",
                theme=None,
            )
    with f_r:
        st.plotly_chart(plot_early_vs_midterm_comparison(eval_report), width="stretch", theme=None)

    # Part 5 I: Model Explanation Section
    st.subheader("Understanding Evaluation Metrics & Scenario Differences")
    ex1, ex2 = st.columns(2)
    with ex1:
        st.markdown(
            f"""
            <div class="section-card">
                <h3>What Do These Metrics Mean?</h3>
                <ul>
                    <li><strong>MAE (Mean Absolute Error):</strong> The average size of prediction errors in grade points (e.g., an MAE of 1.13 means predictions are off by ~1.13 points out of 20 on average).</li>
                    <li><strong>RMSE (Root Mean Squared Error):</strong> Similar to MAE, but penalizes large mistakes (such as unexpected 0 grades) more heavily.</li>
                    <li><strong>R² (Coefficient of Determination):</strong> Measures how much of the variation in final grades the model explains (0.0 means no better than predicting the average; closer to 1.0 is stronger).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ex2:
        st.markdown(
            f"""
            <div class="section-card">
                <h3>Why Midterm Outperforms Early Prediction</h3>
                <p><strong>Early Prediction (Best Test R² = {early['best_test_metrics']['R2']:.4f}, MAE = {early['best_test_metrics']['MAE']:.2f})</strong> relies solely on study habits, attendance, failures, and support before any term exams occur. Many unmeasured classroom factors affect final scores.</p>
                <p><strong>Midterm Prediction (Best Test R² = {midterm['best_test_metrics']['R2']:.4f}, MAE = {midterm['best_test_metrics']['MAE']:.2f})</strong> adds Period 1 (G1) and Period 2 (G2) exam marks, which directly measure subject mastery and dramatically reduce prediction error.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 5: About the Project
# ---------------------------------------------------------------------------
def render_about_page(eval_report: Dict[str, Any]) -> None:
    """Render Page 5: Documentation, methodology, fairness, limitations, and setup guide."""
    render_banner(
        "About the Project",
        "Technical overview, responsible AI design choices, dataset attribution, and instructions for academic evaluation.",
    )
    render_page_guide(
        "This page documents the problem statement, dataset attribution, selected educational features, "
        "Machine Learning methodology, limitations, and ethical safeguards behind the system."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="section-card">
                <h3>Problem Statement</h3>
                <p>Educators often notice academic difficulties only after final exam results are released. By analyzing study habits, attendance records, past failures, support availability, and interim period grades (G1 and G2), predictive analytics can highlight students who may benefit from timely academic support.</p>
                <h3>Project Objectives</h3>
                <ul>
                    <li>Validate and summarize the real student performance CSV dataset cleanly.</li>
                    <li>Prevent data leakage by excluding G3, Avg Score, Performance Category, and separating Early vs Midterm stages.</li>
                    <li>Compare baseline, linear, and ensemble regression pipelines via 5-fold cross-validation.</li>
                    <li>Deliver a connected, interactive Streamlit application with persistent session state and supportive recommendations.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="section-card">
                <h3>Technology Stack</h3>
                <ul>
                    <li><strong>Language:</strong> Python 3.12</li>
                    <li><strong>Web Interface:</strong> Streamlit</li>
                    <li><strong>Data Processing:</strong> Pandas & NumPy</li>
                    <li><strong>Machine Learning:</strong> Scikit-learn (Pipeline, ColumnTransformer, SimpleImputer, StandardScaler, OneHotEncoder, DummyRegressor, LinearRegression, Ridge, RandomForestRegressor, GradientBoostingRegressor)</li>
                    <li><strong>Visualizations:</strong> Plotly, Matplotlib & Seaborn</li>
                    <li><strong>Model Persistence & Reporting:</strong> Joblib & ReportLab</li>
                    <li><strong>Testing:</strong> Pytest</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Selected Educational Features & Fairness Policy")
    selected_rows = [
        {
            "Feature": feat,
            "Display Name": FEATURE_METADATA[feat]["label"],
            "Scenario": "Early & Midterm" if feat not in MIDTERM_EXTRA_NUMERIC_FEATURES else "Midterm Only",
            "Justification": FEATURE_METADATA[feat]["why_selected"],
        }
        for feat in (EARLY_NUMERIC_FEATURES + EARLY_CATEGORICAL_FEATURES + MIDTERM_EXTRA_NUMERIC_FEATURES)
    ]
    st.dataframe(pd.DataFrame(selected_rows), hide_index=True, width="stretch")

    with st.expander("Sensitive & Background Columns Excluded by Default"):
        excl_df = pd.DataFrame(
            [{"Column": k, "Reason Excluded": v} for k, v in EXCLUDED_SENSITIVE_COLUMNS.items()]
        )
        st.dataframe(excl_df, hide_index=True, width="stretch")

    l_col, e_col = st.columns(2)
    with l_col:
        st.markdown(
            """
            <div class="section-card">
                <h3>Limitations</h3>
                <ul>
                    <li><strong>Dataset Scope:</strong> Contains 395 Mathematics records from two Portuguese secondary schools (P. Cortez & A. Silva, 2008). Generalization to other institutions requires local validation.</li>
                    <li><strong>Early-Stage Uncertainty:</strong> Without midterm marks (G1, G2), behavioral indicators alone explain only a modest share of final grade variance (R² ≈ 0.15 on test set).</li>
                    <li><strong>Zero-Score Outliers:</strong> 38 students recorded G3 = 0 (e.g., exam non-completion), which raises squared errors across all regressors.</li>
                    <li><strong>No Causal Proof:</strong> Model associations and permutation importances do not establish cause-and-effect relationships.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e_col:
        st.markdown(
            """
            <div class="section-card">
                <h3>Ethical Considerations & Attribution</h3>
                <ul>
                    <li><strong>Human-in-the-Loop:</strong> Predictions are advisory estimates only and must never replace educator judgment or act as the sole basis for grading or placement.</li>
                    <li><strong>Supportive Framing:</strong> Outputs avoid stigmatizing labels and focus on constructive study and institutional support actions.</li>
                    <li><strong>Privacy & Bias Mitigation:</strong> Sensitive demographic, family, romantic, and alcohol-consumption attributes are excluded from prediction inputs.</li>
                    <li><strong>Dataset License:</strong> UCI Student Performance Dataset (CC BY 4.0) — P. Cortez and A. Silva (2008), <em>FUBUTEC</em>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("How to Run Locally")
    st.code(
        "pip install -r requirements.txt\n"
        "python -m src.train_model\n"
        "pytest -v\n"
        "streamlit run app.py",
        language="bash",
    )


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Initialize global state, sidebar controls, and render active page."""
    apply_styles()
    initialize_session_state()

    with st.sidebar:
        st.markdown("## 🎓 Student Analytics")
        st.caption("Smart Student Performance Prediction System")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=PAGE_OPTIONS,
            key="selected_page",
        )

        st.divider()
        pass_threshold = st.slider(
            "Global Pass Threshold (0–20)",
            min_value=5.0,
            max_value=16.0,
            step=0.5,
            key="pass_threshold",
            help="Single global pass threshold used consistently across all pages, charts, and prediction history.",
        )

        st.divider()
        st.markdown("**Latest Session Prediction**")
        sidebar_latest_placeholder = st.empty()

        st.divider()
        st.markdown("**Responsible AI Reminder**")
        st.caption(
            "Predictions are statistical estimates from historical records and must not be used as the sole basis for decisions about students."
        )

    try:
        df, summary = get_loaded_dataset()
        eval_report = get_evaluation_artifacts()
    except (DatasetNotFoundError, DatasetValidationError, ModelNotFoundError) as exc:
        show_missing_artifact_error(exc)
        return

    if selected_page == "Home / Dashboard":
        render_dashboard_page(df, summary, eval_report, pass_threshold)
    elif selected_page == "Student Performance Prediction":
        render_prediction_page(eval_report, pass_threshold)
    elif selected_page == "Dataset Analysis":
        render_dataset_analysis_page(df, summary, pass_threshold)
    elif selected_page == "Model Performance":
        render_model_performance_page(eval_report, pass_threshold)
    else:
        render_about_page(eval_report)

    # Render sidebar Latest Session Prediction AFTER page handlers so same-rerun updates appear immediately
    with sidebar_latest_placeholder.container():
        latest = st.session_state.get("latest_prediction")
        hist_count = len(st.session_state.get("prediction_history", []))
        if latest:
            sb_interp = interpret_predicted_grade(latest["predicted_grade"], pass_threshold, latest["scenario"])
            sb_status = "Above Threshold" if sb_interp["passes_threshold"] else "Needs Support"
            sb_mode = "Early" if latest["scenario"] == "early" else "Midterm"
            st.markdown(
                f"""
                <div class="sidebar-summary-card">
                    <strong>Score:</strong> {latest['predicted_grade']:.2f} / 20<br/>
                    <strong>Status:</strong> {html.escape(sb_status)}<br/>
                    <strong>Mode:</strong> {html.escape(sb_mode)} &nbsp;|&nbsp; <strong>History:</strong> {hist_count}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption(
                f"No active prediction. History count: {hist_count}."
                if hist_count > 0
                else "No prediction yet. Visit Student Performance Prediction to estimate a score."
            )

    st.session_state["_last_rendered_page"] = selected_page


if __name__ == "__main__":
    main()
