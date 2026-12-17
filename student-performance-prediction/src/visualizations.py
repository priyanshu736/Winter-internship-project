"""Interactive Plotly visualizations for Dashboard, Dataset Analysis, and Model Performance."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

NAVY = "#1E3A5F"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#64748B"
LIGHT_BG = "#FFFFFF"
GRID_COLOR = "#E2E8F0"

STUDYTIME_LABELS = {
    1: "1 (<2h/wk)",
    2: "2 (2–5h/wk)",
    3: "3 (5–10h/wk)",
    4: "4 (>10h/wk)",
}


def _apply_base_layout(fig: go.Figure, title: str, height: int = 400) -> go.Figure:
    """Apply consistent academic dashboard typography and grid styling."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=NAVY)),
        template="plotly_white",
        paper_bgcolor=LIGHT_BG,
        plot_bgcolor=LIGHT_BG,
        height=height,
        margin=dict(l=52, r=28, t=72, b=52),
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=12, color="#0F172A"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color="#0F172A"),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        zeroline=False,
        title_font=dict(color="#1E3A5F"),
        tickfont=dict(color="#334155"),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        zeroline=False,
        title_font=dict(color="#1E3A5F"),
        tickfont=dict(color="#334155"),
    )
    return fig


def plot_grade_distribution(df: pd.DataFrame, pass_threshold: float = 10.0) -> go.Figure:
    """Histogram of actual final grades (G3) with pass threshold and mean indicators."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=df["G3"],
            nbinsx=21,
            marker_color=BLUE,
            opacity=0.88,
            name="Students",
            hovertemplate="Grade G3: %{x}<br>Count: %{y}<extra></extra>",
        )
    )
    mean_g3 = float(df["G3"].mean())
    fig.add_vline(
        x=pass_threshold,
        line_dash="dash",
        line_color=CORAL,
        line_width=2,
        annotation_text=f"Pass ({pass_threshold:.1f})",
        annotation_position="top left",
        annotation_font=dict(color=CORAL, size=11),
    )
    fig.add_vline(
        x=mean_g3,
        line_dash="dot",
        line_color=TEAL,
        line_width=2,
        annotation_text=f"Mean ({mean_g3:.2f})",
        annotation_position="top right",
        annotation_y=0.92,
        annotation_font=dict(color=TEAL, size=11),
    )
    _apply_base_layout(fig, "Distribution of Final Examination Grades (G3, 0–20 Scale)", height=390)
    fig.update_xaxes(title_text="Final Grade (G3)", dtick=2, range=[-0.5, 20.5])
    fig.update_yaxes(title_text="Number of Students")
    return fig


def plot_performance_band_counts(df: pd.DataFrame, pass_threshold: float = 10.0) -> go.Figure:
    """Bar chart summarizing student counts across dynamic grade standing bands."""
    g3 = df["G3"]
    t = round(float(pass_threshold), 1)
    if t < 14.0:
        edges = [-0.01, max(0.0, t - 0.001), 13.999, 15.999, 20.01]
        labels = [
            f"Below Pass (<{t:.1f})",
            f"Passing ({t:.1f}–13.9)",
            "Good (14.0–15.9)",
            "Strong (16.0–20.0)",
        ]
        colors = [CORAL, AMBER, BLUE, TEAL]
    elif t < 16.0:
        edges = [-0.01, t - 0.001, 15.999, 20.01]
        labels = [
            f"Below Pass (<{t:.1f})",
            f"Passing ({t:.1f}–15.9)",
            "Strong (16.0–20.0)",
        ]
        colors = [CORAL, AMBER, TEAL]
    else:
        edges = [-0.01, t - 0.001, 17.999, 20.01]
        labels = [
            f"Below Pass (<{t:.1f})",
            f"Passing ({t:.1f}–17.9)",
            "Strong (18.0–20.0)",
        ]
        colors = [CORAL, BLUE, TEAL]

    bands = pd.cut(g3, bins=edges, labels=labels)
    counts = bands.value_counts().reindex(bands.cat.categories, fill_value=0)

    fig = go.Figure(
        data=[
            go.Bar(
                x=counts.index.astype(str),
                y=counts.values,
                marker_color=colors,
                text=counts.values,
                textposition="outside",
                hovertemplate="%{x}<br>Students: %{y}<extra></extra>",
            )
        ]
    )
    _apply_base_layout(fig, "Student Distribution by Grade Band", height=390)
    fig.update_xaxes(title_text="Performance Band")
    fig.update_yaxes(title_text="Number of Students", range=[0, max(counts.values) * 1.18 + 5])
    return fig


def plot_g1_g2_g3_comparison(df: pd.DataFrame) -> go.Figure:
    """Compare Period 1 (G1), Period 2 (G2), and Final Grade (G3) distributions."""
    melted = df[["G1", "G2", "G3"]].melt(var_name="Term", value_name="Grade")
    fig = px.box(
        melted,
        x="Term",
        y="Grade",
        color="Term",
        points="outliers",
        color_discrete_map={"G1": BLUE, "G2": TEAL, "G3": NAVY},
    )
    _apply_base_layout(fig, "Exam Grade Progression: G1 vs G2 vs Final Grade (G3)", height=400)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Examination Period")
    fig.update_yaxes(title_text="Grade (0–20)", range=[-0.5, 21])
    return fig


def plot_studytime_vs_g3(df: pd.DataFrame) -> go.Figure:
    """Compare final grade distribution across weekly study time categories."""
    plot_df = df.copy()
    plot_df["Study Time"] = plot_df["studytime"].map(STUDYTIME_LABELS).fillna(plot_df["studytime"].astype(str))
    order = [STUDYTIME_LABELS[k] for k in sorted(STUDYTIME_LABELS) if STUDYTIME_LABELS[k] in plot_df["Study Time"].values]

    fig = px.box(
        plot_df,
        x="Study Time",
        y="G3",
        color="Study Time",
        category_orders={"Study Time": order},
        color_discrete_sequence=[CORAL, AMBER, BLUE, TEAL],
    )
    _apply_base_layout(fig, "Weekly Study Time vs Final Grade (G3)", height=400)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Weekly Study Time")
    fig.update_yaxes(title_text="Final Grade (G3)", range=[-0.5, 21])
    return fig


def plot_absences_vs_g3(df: pd.DataFrame, pass_threshold: float = 10.0) -> go.Figure:
    """Scatter plot showing relationship between absences and final grade G3."""
    plot_df = df.copy()
    plot_df["Status"] = np.where(
        plot_df["G3"] >= pass_threshold,
        f"Above Threshold (>= {pass_threshold:.1f})",
        f"Below Threshold (< {pass_threshold:.1f})",
    )
    fig = px.scatter(
        plot_df,
        x="absences",
        y="G3",
        color="Status",
        opacity=0.78,
        color_discrete_map={
            f"Above Threshold (>= {pass_threshold:.1f})": TEAL,
            f"Below Threshold (< {pass_threshold:.1f})": CORAL,
        },
        hover_data=["studytime", "failures"],
    )
    fig.add_hline(y=pass_threshold, line_dash="dash", line_color=SLATE, line_width=1.5)
    _apply_base_layout(fig, "School Absences vs Final Grade (G3)", height=400)
    fig.update_xaxes(title_text="Number of Absences")
    fig.update_yaxes(title_text="Final Grade (G3)", range=[-0.5, 21])
    return fig


def plot_failures_vs_g3(df: pd.DataFrame) -> go.Figure:
    """Box plot comparing final grades across past academic failure counts."""
    plot_df = df.copy()
    plot_df["Past Failures"] = plot_df["failures"].astype(int).astype(str)
    order = [str(k) for k in sorted(df["failures"].dropna().astype(int).unique())]

    fig = px.box(
        plot_df,
        x="Past Failures",
        y="G3",
        color="Past Failures",
        category_orders={"Past Failures": order},
        color_discrete_sequence=[TEAL, AMBER, "#EA580C", CORAL],
    )
    _apply_base_layout(fig, "Past Academic Failures vs Final Grade (G3)", height=400)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Number of Past Academic Failures")
    fig.update_yaxes(title_text="Final Grade (G3)", range=[-0.5, 21])
    return fig


def plot_support_comparison(df: pd.DataFrame, column: str, title: str) -> go.Figure:
    """Box + mean comparison of G3 by an educational support categorical column."""
    fig = px.box(
        df,
        x=column,
        y="G3",
        color=column,
        color_discrete_map={"yes": TEAL, "no": AMBER},
    )
    _apply_base_layout(fig, title, height=370)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text=column)
    fig.update_yaxes(title_text="Final Grade (G3)", range=[-0.5, 21])
    return fig


def plot_all_support_overview(df: pd.DataFrame, cols: List[str]) -> go.Figure:
    """Grouped bar chart comparing average G3 across Yes/No educational support features."""
    rows = []
    for col in cols:
        if col in df.columns:
            grouped = df.groupby(col)["G3"].agg(["mean", "count"]).reset_index()
            for _, row in grouped.iterrows():
                rows.append(
                    {
                        "Feature": col,
                        "Response": str(row[col]),
                        "Mean G3": round(float(row["mean"]), 2),
                        "Count": int(row["count"]),
                    }
                )
    summary_df = pd.DataFrame(rows)
    fig = px.bar(
        summary_df,
        x="Feature",
        y="Mean G3",
        color="Response",
        barmode="group",
        text="Mean G3",
        color_discrete_map={"yes": TEAL, "no": SLATE},
        hover_data=["Count"],
    )
    fig.update_traces(textposition="outside")
    _apply_base_layout(fig, "Average Final Grade (G3) by Educational Support Indicators", height=420)
    fig.update_xaxes(title_text="Educational Support Feature")
    fig.update_yaxes(title_text="Mean Final Grade (G3)", range=[0, 16])
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, cols: Optional[List[str]] = None) -> go.Figure:
    """Annotated correlation heatmap of selected numeric educational features."""
    selected = cols or [
        c for c in ["studytime", "failures", "traveltime", "absences", "G1", "G2", "G3"] if c in df.columns
    ]
    corr = df[selected].corr(numeric_only=True).round(2)

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmid=0.0,
            zmin=-1.0,
            zmax=1.0,
            text=corr.values,
            texttemplate="%{text:.2f}",
            hovertemplate="%{y} vs %{x}<br>Correlation r = %{z:.2f}<extra></extra>",
        )
    )
    _apply_base_layout(fig, "Correlation Matrix of Numeric Educational Features & Grades", height=450)
    fig.update_xaxes(title_text="Feature")
    fig.update_yaxes(title_text="Feature", autorange="reversed")
    return fig


def plot_categorical_distributions(df: pd.DataFrame, cols: List[str]) -> go.Figure:
    """Stacked percentage bar chart showing distributions of educational categorical features."""
    rows = []
    for col in cols:
        if col in df.columns:
            counts = df[col].value_counts()
            total = counts.sum()
            for val, cnt in counts.items():
                rows.append(
                    {
                        "Feature": col,
                        "Category": str(val),
                        "Count": int(cnt),
                        "Percentage": round(float(cnt / total * 100), 1),
                    }
                )
    dist_df = pd.DataFrame(rows)
    fig = px.bar(
        dist_df,
        x="Feature",
        y="Percentage",
        color="Category",
        text="Count",
        barmode="stack",
        color_discrete_map={"yes": BLUE, "no": "#CBD5E1"},
    )
    fig.update_traces(textposition="inside")
    _apply_base_layout(fig, "Distribution of Educational Support Categories (% and Count)", height=400)
    fig.update_xaxes(title_text="Categorical Feature")
    fig.update_yaxes(title_text="Percentage of Students (%)", range=[0, 105])
    return fig


def plot_prediction_gauge(predicted_grade: float, pass_threshold: float = 10.0) -> go.Figure:
    """Visual 0–20 grade gauge indicator with configurable pass threshold."""
    bar_color = TEAL if predicted_grade >= pass_threshold else CORAL
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=predicted_grade,
            number={"suffix": " / 20", "font": {"size": 34, "color": NAVY}},
            delta={
                "reference": pass_threshold,
                "increasing": {"color": TEAL},
                "decreasing": {"color": CORAL},
                "suffix": " vs threshold",
            },
            title={"text": "Predicted Final Grade (G3)", "font": {"size": 16, "color": NAVY}},
            gauge={
                "axis": {"range": [0, 20], "tickwidth": 1, "tickcolor": NAVY},
                "bar": {"color": bar_color, "thickness": 0.32},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": GRID_COLOR,
                "steps": [
                    {"range": [0, pass_threshold], "color": "#FEE2E2"},
                    {"range": [pass_threshold, 14], "color": "#FEF3C7"},
                    {"range": [14, 16], "color": "#DBEAFE"},
                    {"range": [16, 20], "color": "#CCFBF1"},
                ],
                "threshold": {
                    "line": {"color": NAVY, "width": 4},
                    "thickness": 0.8,
                    "value": pass_threshold,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=46, b=12),
        paper_bgcolor=LIGHT_BG,
        font=dict(family="Segoe UI, Inter, Arial, sans-serif"),
    )
    return fig


def plot_model_comparison_metrics(
    comparison_rows: List[Dict[str, Any]],
    scenario_title: str,
) -> go.Figure:
    """Side-by-side grouped bar chart comparing CV & Test RMSE and R² across models."""
    comp_df = pd.DataFrame(comparison_rows)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Error Comparison (Lower RMSE is Better)", "Explained Variance (Higher R² is Better)"),
    )
    fig.add_trace(
        go.Bar(name="5-Fold CV RMSE", x=comp_df["model"], y=comp_df["cv_rmse"], marker_color=BLUE),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="Test RMSE", x=comp_df["model"], y=comp_df["test_rmse"], marker_color=NAVY),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="5-Fold CV R²", x=comp_df["model"], y=comp_df["cv_r2"], marker_color=TEAL),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(name="Test R²", x=comp_df["model"], y=comp_df["test_r2"], marker_color=AMBER),
        row=1,
        col=2,
    )
    fig.update_layout(
        title=dict(text=f"Algorithm Comparison — {scenario_title}", font=dict(size=15, color=NAVY)),
        barmode="group",
        template="plotly_white",
        paper_bgcolor=LIGHT_BG,
        plot_bgcolor=LIGHT_BG,
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=12, color="#0F172A"),
        height=440,
        margin=dict(l=52, r=28, t=96, b=95),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5, font=dict(color="#0F172A")),
    )
    fig.update_xaxes(tickangle=-20, title_font=dict(color="#1E3A5F"), tickfont=dict(color="#334155"))
    fig.update_yaxes(title_text="RMSE (Grade Points)", title_font=dict(color="#1E3A5F"), tickfont=dict(color="#334155"), row=1, col=1)
    fig.update_yaxes(title_text="R² Score", title_font=dict(color="#1E3A5F"), tickfont=dict(color="#334155"), row=1, col=2)
    return fig


def plot_early_vs_midterm_comparison(eval_report: Dict[str, Any]) -> go.Figure:
    """Compare winning Early vs Midterm models on held-out test MAE, RMSE, and R²."""
    early = eval_report["scenarios"]["early"]
    midterm = eval_report["scenarios"]["midterm"]

    metrics = ["Test MAE", "Test RMSE", "Test R²"]
    early_vals = [
        early["best_test_metrics"]["MAE"],
        early["best_test_metrics"]["RMSE"],
        early["best_test_metrics"]["R2"],
    ]
    midterm_vals = [
        midterm["best_test_metrics"]["MAE"],
        midterm["best_test_metrics"]["RMSE"],
        midterm["best_test_metrics"]["R2"],
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                name=f"Early ({early['best_model']})",
                x=metrics,
                y=early_vals,
                text=[f"{v:.3f}" for v in early_vals],
                textposition="outside",
                marker_color=AMBER,
            ),
            go.Bar(
                name=f"Midterm ({midterm['best_model']})",
                x=metrics,
                y=midterm_vals,
                text=[f"{v:.3f}" for v in midterm_vals],
                textposition="outside",
                marker_color=TEAL,
            ),
        ]
    )
    _apply_base_layout(
        fig,
        "Early Prediction (No G1/G2) vs Midterm Prediction (With G1 & G2) — Test Performance",
        height=420,
    )
    fig.update_layout(
        barmode="group",
        margin=dict(l=52, r=28, t=88, b=52),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="center", x=0.5, font=dict(color="#0F172A")),
    )
    fig.update_xaxes(title_text="Evaluation Metric")
    fig.update_yaxes(title_text="Metric Value", range=[0, max(early_vals + midterm_vals) * 1.24])
    return fig


def plot_actual_vs_predicted(
    actual: List[float],
    predicted: List[float],
    model_name: str,
    pass_threshold: float = 10.0,
) -> go.Figure:
    """Scatter plot of actual vs predicted test grades with y=x reference line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual,
            y=predicted,
            mode="markers",
            name="Test Students",
            marker=dict(color=BLUE, size=9, opacity=0.75, line=dict(width=1, color="white")),
            hovertemplate="Actual G3: %{x:.1f}<br>Predicted G3: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 20],
            y=[0, 20],
            mode="lines",
            name="Ideal Prediction (y = x)",
            line=dict(color=CORAL, dash="dash", width=2),
        )
    )
    fig.add_vline(x=pass_threshold, line_dash="dot", line_color=SLATE, line_width=1)
    fig.add_hline(y=pass_threshold, line_dash="dot", line_color=SLATE, line_width=1)

    _apply_base_layout(fig, f"Actual vs Predicted Final Grades ({model_name})", height=410)
    fig.update_xaxes(title_text="Actual Final Grade (G3)", range=[-0.5, 20.5])
    fig.update_yaxes(title_text="Predicted Final Grade (G3)", range=[-0.5, 20.5])
    return fig


def plot_residual_analysis(
    predicted: List[float],
    residuals: List[float],
    model_name: str,
) -> go.Figure:
    """Two-panel residual diagnostics: residuals vs predicted and residual histogram."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Residuals vs Predicted Grades", "Residual Error Distribution"),
    )
    fig.add_trace(
        go.Scatter(
            x=predicted,
            y=residuals,
            mode="markers",
            name="Residual (Actual - Pred)",
            marker=dict(color=NAVY, size=8, opacity=0.75),
            hovertemplate="Predicted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color=CORAL, line_width=1.8, row=1, col=1)

    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=18,
            name="Error Count",
            marker_color=TEAL,
            opacity=0.85,
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=0, line_dash="dash", line_color=CORAL, line_width=1.8, row=1, col=2)

    fig.update_layout(
        title=dict(text=f"Residual Diagnostics — {model_name}", font=dict(size=15, color=NAVY)),
        template="plotly_white",
        paper_bgcolor=LIGHT_BG,
        plot_bgcolor=LIGHT_BG,
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=12, color="#0F172A"),
        height=390,
        showlegend=False,
        margin=dict(l=52, r=28, t=72, b=52),
    )
    fig.update_xaxes(title_text="Predicted Grade (G3)", title_font=dict(color="#1E3A5F"), tickfont=dict(color="#334155"), row=1, col=1)
    fig.update_yaxes(title_text="Residual (Actual - Predicted)", title_font=dict(color="#1E3A5F"), tickfont=dict(color="#334155"), row=1, col=1)
    fig.update_xaxes(title_text="Residual Error (Grade Points)", title_font=dict(color="#1E3A5F"), tickfont=dict(color="#334155"), row=1, col=2)
    fig.update_yaxes(title_text="Frequency", title_font=dict(color="#1E3A5F"), tickfont=dict(color="#334155"), row=1, col=2)
    return fig


def plot_permutation_importance(
    importances: List[Dict[str, Any]],
    model_name: str,
) -> go.Figure:
    """Horizontal bar chart of permutation feature importance on held-out test set."""
    sorted_items = sorted(importances, key=lambda x: x["importance_mean"])
    labels = [f"{item['label']} ({item['feature']})" for item in sorted_items]
    means = [item["importance_mean"] for item in sorted_items]
    stds = [item["importance_std"] for item in sorted_items]
    colors = [TEAL if m > 0 else SLATE for m in means]

    fig = go.Figure(
        data=[
            go.Bar(
                x=means,
                y=labels,
                orientation="h",
                marker_color=colors,
                error_x=dict(type="data", array=stds, visible=True),
                hovertemplate="%{y}<br>Permutation R² Drop: %{x:.4f}<extra></extra>",
            )
        ]
    )
    _apply_base_layout(fig, f"Permutation Feature Importance ({model_name})", height=420)
    fig.update_xaxes(title_text="Mean Decrease in Test R² when Shuffled")
    fig.update_yaxes(title_text="Input Feature")
    return fig


def plot_average_g1_g2_g3_comparison(df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing mean G1, G2, and Final Grade (G3) across the dataset."""
    terms = ["Period 1 (G1)", "Period 2 (G2)", "Final Grade (G3)"]
    means = [float(df["G1"].mean()), float(df["G2"].mean()), float(df["G3"].mean())]
    medians = [float(df["G1"].median()), float(df["G2"].median()), float(df["G3"].median())]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Mean Grade",
                x=terms,
                y=means,
                text=[f"{v:.2f}" for v in means],
                textposition="outside",
                marker_color=[BLUE, TEAL, NAVY],
            ),
            go.Scatter(
                name="Median Grade",
                x=terms,
                y=medians,
                mode="markers+lines",
                marker=dict(color=AMBER, size=10),
                line=dict(color=AMBER, dash="dot", width=2),
            ),
        ]
    )
    _apply_base_layout(fig, "Average Exam Score Comparison: G1 vs G2 vs Final Grade (G3)", height=380)
    fig.update_xaxes(title_text="Examination Period")
    fig.update_yaxes(title_text="Score (0–20 Scale)", range=[0, 16])
    return fig


def plot_prediction_vs_historical(
    df: pd.DataFrame,
    predicted_grade: float,
    student_inputs: Dict[str, Any],
    pass_threshold: float = 10.0,
) -> go.Figure:
    """Compare individual predicted grade & inputs against actual historical records."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Estimated Grade vs Historical G3 Distribution",
            "Student Profile vs Historical Average",
        ),
        horizontal_spacing=0.14,
    )

    hist_mean_g3 = float(df["G3"].mean())
    fig.add_trace(
        go.Histogram(
            x=df["G3"],
            nbinsx=21,
            marker_color=BLUE,
            opacity=0.75,
            name="Historical Students (G3)",
            hovertemplate="Actual G3: %{x}<br>Students: %{y}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_vline(
        x=hist_mean_g3,
        line_dash="dot",
        line_color=NAVY,
        line_width=2,
        annotation_text=f"Hist. Mean ({hist_mean_g3:.2f})",
        annotation_position="top left",
        row=1,
        col=1,
    )
    fig.add_vline(
        x=predicted_grade,
        line_dash="solid",
        line_color=TEAL,
        line_width=3,
        annotation_text=f"Estimate ({predicted_grade:.2f})",
        annotation_position="top right",
        annotation_y=0.88,
        row=1,
        col=1,
    )
    fig.add_vline(
        x=pass_threshold,
        line_dash="dash",
        line_color=CORAL,
        line_width=1.8,
        row=1,
        col=1,
    )

    # Panel 2: Compare key behavioral inputs side-by-side
    categories = ["Study Time (1–4)", "Past Failures (0–3)", "Absences (Count)"]
    student_vals = [
        float(student_inputs.get("studytime", 2)),
        float(student_inputs.get("failures", 0)),
        float(student_inputs.get("absences", 4)),
    ]
    hist_means = [
        float(df["studytime"].mean()),
        float(df["failures"].mean()),
        float(df["absences"].mean()),
    ]
    fig.add_trace(
        go.Bar(
            name="Latest Student Input",
            x=categories,
            y=student_vals,
            text=[f"{v:.1f}" for v in student_vals],
            textposition="outside",
            marker_color=TEAL,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="Historical Average",
            x=categories,
            y=hist_means,
            text=[f"{v:.2f}" for v in hist_means],
            textposition="outside",
            marker_color=SLATE,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text="My Latest Prediction (Estimate) vs Actual Historical Students",
            font=dict(size=15, color=NAVY),
        ),
        template="plotly_white",
        paper_bgcolor=LIGHT_BG,
        plot_bgcolor=LIGHT_BG,
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=12, color="#0F172A"),
        height=420,
        barmode="group",
        margin=dict(l=52, r=28, t=88, b=52),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="center",
            x=0.5,
            font=dict(color="#0F172A"),
        ),
    )
    fig.update_xaxes(title_text="Grade G3 (0–20)", dtick=2, range=[-0.5, 20.5], row=1, col=1)
    fig.update_yaxes(title_text="Number of Historical Students", row=1, col=1)
    fig.update_xaxes(title_text="Educational Indicator", row=1, col=2)
    fig.update_yaxes(
        title_text="Value",
        range=[0, max(student_vals + hist_means) * 1.25 + 2],
        row=1,
        col=2,
    )
    return fig


def plot_selected_metrics_comparison(
    comparison_rows: List[Dict[str, Any]],
    selected_metrics: List[str],
    scenario_title: str,
    selected_algorithm: str,
) -> go.Figure:
    """Compare all 5 algorithms across user-selected evaluation metrics on held-out test split."""
    comp_df = pd.DataFrame(comparison_rows)
    metric_key_map = {
        "MAE": ("test_mae", BLUE),
        "MSE": ("test_mse", SLATE),
        "RMSE": ("test_rmse", NAVY),
        "R²": ("test_r2", TEAL),
    }

    fig = go.Figure()
    for metric in selected_metrics:
        col_key, base_color = metric_key_map[metric]
        colors = [
            AMBER if m == selected_algorithm else base_color for m in comp_df["model"]
        ]
        fig.add_trace(
            go.Bar(
                name=f"Test {metric}",
                x=comp_df["model"],
                y=comp_df[col_key],
                text=[f"{v:.3f}" for v in comp_df[col_key]],
                textposition="outside",
                marker_color=colors if len(selected_metrics) == 1 else base_color,
            )
        )

    _apply_base_layout(
        fig,
        f"Held-Out Test Metric Comparison ({', '.join(selected_metrics)}) — {scenario_title}",
        height=420,
    )
    fig.update_layout(barmode="group", margin=dict(l=52, r=28, t=80, b=88))
    fig.update_xaxes(title_text="Algorithm (Selected Model Highlighted)" if len(selected_metrics) == 1 else "Algorithm", tickangle=-18)
    fig.update_yaxes(title_text="Metric Value")
    return fig


def plot_cv_score_comparison(
    comparison_rows: List[Dict[str, Any]],
    metric: str,
    scenario_title: str,
) -> go.Figure:
    """Compare 5-fold Cross-Validation vs Held-out Test performance for a chosen metric."""
    comp_df = pd.DataFrame(comparison_rows)
    cv_col = {
        "MAE": "cv_mae",
        "MSE": "cv_mse",
        "RMSE": "cv_rmse",
        "R²": "cv_r2",
    }[metric]
    test_col = {
        "MAE": "test_mae",
        "MSE": "test_mse",
        "RMSE": "test_rmse",
        "R²": "test_r2",
    }[metric]

    fig = go.Figure(
        data=[
            go.Bar(
                name=f"5-Fold CV {metric} (Training Split)",
                x=comp_df["model"],
                y=comp_df[cv_col],
                text=[f"{v:.3f}" for v in comp_df[cv_col]],
                textposition="outside",
                marker_color=BLUE,
            ),
            go.Bar(
                name=f"Held-Out Test {metric}",
                x=comp_df["model"],
                y=comp_df[test_col],
                text=[f"{v:.3f}" for v in comp_df[test_col]],
                textposition="outside",
                marker_color=TEAL,
            ),
        ]
    )
    _apply_base_layout(
        fig,
        f"5-Fold Cross-Validation vs Test {metric} — {scenario_title}",
        height=410,
    )
    fig.update_layout(barmode="group", margin=dict(l=52, r=28, t=80, b=88))
    fig.update_xaxes(title_text="Algorithm (Dummy Baseline Included)", tickangle=-18)
    fig.update_yaxes(title_text=metric)
    return fig
