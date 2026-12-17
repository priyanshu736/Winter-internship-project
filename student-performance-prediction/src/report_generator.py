"""Generate the final Project_Report.pdf from real evaluation metrics and UI screenshots."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import PROJECT_ROOT, REPORTS_DIR, SCREENSHOTS_DIR

REPORT_PDF_PATH = PROJECT_ROOT / "Project_Report.pdf"
EVALUATION_JSON_PATH = REPORTS_DIR / "model_evaluation.json"

NAVY = colors.HexColor("#1E3A5F")
BLUE = colors.HexColor("#2563EB")
TEAL = colors.HexColor("#0D9488")
LIGHT_BG = colors.HexColor("#F8FAFC")
ROW_ALT = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#0F172A")
TEXT_MUTED = colors.HexColor("#475569")


def _build_styles() -> Dict[str, ParagraphStyle]:
    """Create consistent typography styles for the PDF report."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            textColor=NAVY,
            spaceAfter=10,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=17,
            textColor=TEXT_MUTED,
            spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "Heading1Custom",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14.5,
            leading=19,
            textColor=NAVY,
            spaceBefore=14,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "Heading2Custom",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=BLUE,
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14.5,
            textColor=TEXT_DARK,
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            leftIndent=16,
            bulletIndent=6,
            textColor=TEXT_DARK,
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "CaptionCustom",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=12.5,
            textColor=TEXT_MUTED,
            alignment=1,
            spaceBefore=4,
            spaceAfter=12,
        ),
        "code": ParagraphStyle(
            "CodeCustom",
            parent=base["Code"],
            fontName="Courier",
            fontSize=8.8,
            leading=12,
            backColor=LIGHT_BG,
            borderPadding=7,
            textColor=TEXT_DARK,
            spaceAfter=6,
        ),
        "cell": ParagraphStyle(
            "CellCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=10.5,
            textColor=TEXT_DARK,
        ),
        "cell_header": ParagraphStyle(
            "CellHeaderCustom",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10.5,
            textColor=colors.white,
        ),
    }


def _styled_table(
    data: List[List[str]],
    col_widths: List[float],
    styles: Dict[str, ParagraphStyle],
) -> Table:
    """Create a cleanly styled ReportLab table with wrapped cell text."""
    wrapped_rows: List[List[Paragraph]] = []
    for r_idx, row in enumerate(data):
        cell_style = styles["cell_header"] if r_idx == 0 else styles["cell"]
        wrapped_rows.append([Paragraph(str(val), cell_style) for val in row])

    tbl = Table(wrapped_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _add_page_footer(canvas, doc) -> None:
    """Render subtle footer and page number on every page except cover."""
    canvas.saveState()
    page_num = canvas.getPageNumber()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(
        doc.leftMargin,
        0.45 * inch,
        "Smart Student Performance Prediction System — Academic ML Project Report",
    )
    canvas.drawRightString(
        A4[0] - doc.rightMargin,
        0.45 * inch,
        f"Page {page_num}",
    )
    canvas.restoreState()


def _scaled_image(path: Path, max_width: float, max_height: float) -> Image:
    """Load an image preserving its original aspect ratio inside max bounds."""
    with PILImage.open(path) as img:
        w, h = img.size
    ratio = min(max_width / w, max_height / h)
    return Image(str(path), width=w * ratio, height=h * ratio)


def generate_project_report(
    eval_path: Path = EVALUATION_JSON_PATH,
    screenshots_dir: Path = SCREENSHOTS_DIR,
    output_pdf_path: Path = REPORT_PDF_PATH,
) -> Path:
    """Build Project_Report.pdf strictly from saved evaluation results and real screenshots."""
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Evaluation report JSON missing at '{eval_path}'. Run `python -m src.train_model` first."
        )

    report: Dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8"))
    ds = report["dataset_summary"]
    early = report["scenarios"]["early"]
    midterm = report["scenarios"]["midterm"]
    styles = _build_styles()

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="Smart Student Performance Prediction System - Project Report",
        author="Student ML Project Submission",
    )
    content_width = A4[0] - 1.3 * inch
    story: List[Any] = []

    # ------------------------------------------------------------------
    # Cover / Header Section
    # ------------------------------------------------------------------
    story.append(Spacer(1, 0.35 * inch))
    story.append(Paragraph("Smart Student Performance Prediction System", styles["title"]))
    story.append(
        Paragraph(
            "An Ethical, Dual-Stage Machine Learning Web Application for Academic Outcome Estimation & Supportive Study Guidance",
            styles["subtitle"],
        )
    )

    cover_summary = [
        ["Project Component", "Verified Specification"],
        ["Application Framework", "Python 3.12 + Streamlit Interactive Dashboard"],
        ["Dataset", f"UCI Student Performance (Mathematics) — {ds['total_records']} records, {ds['total_columns']} columns"],
        ["Target Variable", "G3 — Final Examination Grade (0 to 20 scale)"],
        ["Model A (Early Prediction)", f"{early['best_model']} (Test MAE: {early['best_test_metrics']['MAE']:.4f}, RMSE: {early['best_test_metrics']['RMSE']:.4f}, R²: {early['best_test_metrics']['R2']:.4f})"],
        ["Model B (Midterm Prediction)", f"{midterm['best_model']} (Test MAE: {midterm['best_test_metrics']['MAE']:.4f}, RMSE: {midterm['best_test_metrics']['RMSE']:.4f}, R²: {midterm['best_test_metrics']['R2']:.4f})"],
        ["Report Generated", datetime.now().strftime("%Y-%m-%d")],
    ]
    story.append(_styled_table(cover_summary, [2.1 * inch, content_width - 2.1 * inch], styles))
    story.append(Spacer(1, 0.25 * inch))

    # 1 & 2. Title & Introduction
    story.append(Paragraph("1. Introduction", styles["h1"]))
    story.append(
        Paragraph(
            "The Smart Student Performance Prediction System is an end-to-end Machine Learning web application built "
            "with Python, Scikit-learn, Pandas, Plotly, ReportLab, and Streamlit. It assists educators and students "
            "in understanding how study habits, attendance, past academic history, educational support, and interim "
            "term marks relate to final examination outcomes (G3 on a 0–20 grading scale).",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Rather than generating opaque numeric scores alone, the platform provides two separated prediction models "
            "(Early vs. Midterm), configurable pass-threshold alignment, non-causal factor highlights, and respectful, "
            "practical study recommendations. All predictions are explicitly framed as statistical estimates and must never "
            "serve as the sole basis for academic decisions.",
            styles["body"],
        )
    )

    # 3. Problem Statement
    story.append(Paragraph("2. Problem Statement", styles["h1"]))
    story.append(
        Paragraph(
            "Academic institutions frequently identify struggling learners only after final examinations conclude, when "
            "remedial intervention is too late. Simultaneously, naive predictive models risk leaking future examination "
            "scores or relying on sensitive demographic and family-background attributes that introduce unfair bias. "
            "There is a clear need for a leakage-free, transparent, and educationally grounded prediction system.",
            styles["body"],
        )
    )

    # 4. Project Objectives
    story.append(Paragraph("3. Project Objectives", styles["h1"]))
    objectives = [
        "Load, validate, and summarize the actual CSV student dataset with comma/semicolon delimiter support and automatic index-column removal.",
        "Prevent data leakage by excluding G3, Avg Score, and Performance Category from inputs and cleanly separating Early (no G1/G2) and Midterm (with G1/G2) modeling scenarios.",
        "Avoid sensitive demographic, family-background, romantic, and alcohol-consumption inputs by default in favor of educationally actionable attributes.",
        "Compare Dummy baseline, Linear Regression, Ridge Regression, Random Forest, and Gradient Boosting pipelines using 5-fold cross-validation.",
        "Deliver a 5-page Streamlit web application featuring interactive visualizations, configurable pass thresholds, and rule-based study guidance.",
    ]
    for obj in objectives:
        story.append(Paragraph(f"• {obj}", styles["bullet"]))

    # 5. Dataset Description
    story.append(Paragraph("4. Dataset Description & Feature Selection Policy", styles["h1"]))
    unusual = ds["unusual_values"]
    story.append(
        Paragraph(
            f"The system uses the real UCI Student Performance Mathematics dataset (P. Cortez & A. Silva, 2008; CC BY 4.0 license), "
            f"containing <b>{ds['total_records']} student records</b> and <b>{ds['total_columns']} columns</b> "
            f"with <b>{ds['missing_values_total']} missing values</b> and <b>{ds['duplicate_rows']} duplicate rows</b>. "
            f"Final grade (G3) spans 0.0 to 20.0 with a mean of {ds['g3_stats']['mean']:.2f} (std {ds['g3_stats']['std']:.2f}, "
            f"median {ds['g3_stats']['median']:.1f}). Notable data patterns include {unusual['zero_g3_count']} zero G3 scores "
            f"and {unusual['high_absences_gt_30_count']} students with more than 30 absences (maximum {int(unusual['max_absences'] or 0)}).",
            styles["body"],
        )
    )

    feature_rows = [["Feature", "Type", "Stage", "Educational Rationale"]]
    for feat in early["all_features"] + ["G1", "G2"]:
        meta = report["feature_metadata"][feat]
        stage = "Early & Midterm" if feat not in ("G1", "G2") else "Midterm Only"
        feature_rows.append([feat, meta["kind"].title(), stage, meta["why_selected"]])
    story.append(_styled_table(feature_rows, [0.95 * inch, 0.85 * inch, 1.15 * inch, content_width - 2.95 * inch], styles))
    story.append(Spacer(1, 0.08 * inch))
    story.append(
        Paragraph(
            "Sensitive demographic, family, socioeconomic, romantic, and alcohol attributes (e.g., sex, age, Mjob, Fjob, "
            "Medu, Fedu, Pstatus, romantic, Dalc, Walc) are excluded by default to uphold student privacy and fairness.",
            styles["body"],
        )
    )

    # 6. Dataset Preprocessing
    story.append(Paragraph("5. Dataset Preprocessing & Pipeline Architecture", styles["h1"]))
    prep_points = [
        "Delimiter & Index Cleaning: Automatically detects comma or semicolon separators, removes 'Unnamed: 0' index columns if present, and trims whitespace.",
        "Validation & Leakage Guards: Verifies G3 range (0–20), checks missing/duplicate records, and raises errors if G3 or derived columns appear in feature inputs.",
        "ColumnTransformer Pipeline: Numeric attributes undergo median SimpleImputer + StandardScaler; categorical attributes undergo most-frequent SimpleImputer + OneHotEncoder(handle_unknown='ignore').",
    ]
    for p in prep_points:
        story.append(Paragraph(f"• {p}", styles["bullet"]))

    # 7, 8, 9. Algorithms, Methodology, Metrics
    story.append(Paragraph("6. Machine Learning Algorithms & Training Methodology", styles["h1"]))
    story.append(
        Paragraph(
            f"The dataset is partitioned into a reproducible 80/20 train-test split ({early['train_samples']} training, "
            f"{early['test_samples']} held-out test records; random_state={report['random_state']}). Five regression approaches "
            "are evaluated strictly via 5-fold cross-validation on the training set before selecting the best pipeline:",
            styles["body"],
        )
    )
    algo_bullets = [
        "Dummy Regressor (Mean Baseline): Provides a non-informative benchmark to verify genuine model skill.",
        "Linear Regression & Ridge Regression (L2 regularization, alpha=10.0): Interpretable linear baselines.",
        "Random Forest Regressor (200 trees, max_depth=6, min_samples_leaf=5): Captures non-linear interactions.",
        "Gradient Boosting Regressor (100 estimators, max_depth=3, lr=0.05): Sequentially refines residual errors.",
    ]
    for ab in algo_bullets:
        story.append(Paragraph(f"• {ab}", styles["bullet"]))

    story.append(
        Paragraph(
            "<b>Evaluation Metrics:</b> Models are scored using Mean Absolute Error (MAE), Mean Squared Error (MSE), "
            "Root Mean Squared Error (RMSE), and Coefficient of Determination (R²). Model selection relies solely on "
            "5-fold cross-validation R² (tie-broken by CV RMSE) on the training split to prevent test-set leakage.",
            styles["body"],
        )
    )

    # 10. Actual Project Results
    story.append(Paragraph("7. Actual Model Evaluation Results", styles["h1"]))
    for label, sc in (("Model A: Early Prediction (Without G1 & G2)", early), ("Model B: Midterm Prediction (With G1 & G2)", midterm)):
        story.append(Paragraph(label, styles["h2"]))
        tbl_rows = [["Algorithm", "CV MAE", "CV RMSE", "CV R²", "Test MAE", "Test MSE", "Test RMSE", "Test R²"]]
        for r in sc["model_comparison"]:
            marker = " *" if r["model"] == sc["best_model"] else ""
            tbl_rows.append(
                [
                    f"{r['model']}{marker}",
                    f"{r['cv_mae']:.4f}",
                    f"{r['cv_rmse']:.4f}",
                    f"{r['cv_r2']:.4f}",
                    f"{r['test_mae']:.4f}",
                    f"{r['test_mse']:.4f}",
                    f"{r['test_rmse']:.4f}",
                    f"{r['test_r2']:.4f}",
                ]
            )
        w_algo = 1.75 * inch
        w_num = (content_width - w_algo) / 7.0
        story.append(_styled_table(tbl_rows, [w_algo] + [w_num] * 7, styles))
        story.append(
            Paragraph(
                f"* Selected winner via CV: <b>{sc['best_model']}</b> — Held-out Test MAE: {sc['best_test_metrics']['MAE']:.4f}, "
                f"RMSE: {sc['best_test_metrics']['RMSE']:.4f}, R²: {sc['best_test_metrics']['R2']:.4f}.",
                styles["body"],
            )
        )

    # 11. System Architecture / Workflow
    arch_rows = [
        ["Layer / Module", "Responsibility"],
        ["src/data_loader.py", "Resolves CSV path, auto-detects ',' or ';', strips Unnamed columns, validates schema & summary"],
        ["src/preprocessing.py", "Enforces sensitive-attribute & anti-leakage policy; builds Scikit-learn ColumnTransformer"],
        ["src/train_model.py", "Runs 80/20 split, 5-fold CV selection, trains Early & Midterm pipelines, saves .joblib & JSON"],
        ["src/predict.py", "Loads saved Joblib pipelines, validates user inputs, computes interpretation & recommendations"],
        ["src/visualizations.py", "Generates interactive Plotly charts for Dashboard, EDA, Gauge, Residuals, and Importances"],
        ["app.py", "Provides responsive 5-page Streamlit educational web application with configurable pass threshold"],
    ]
    story.append(
        KeepTogether(
            [
                Paragraph("8. System Architecture & Workflow", styles["h1"]),
                _styled_table(arch_rows, [1.65 * inch, content_width - 1.65 * inch], styles),
                Spacer(1, 0.08 * inch),
            ]
        )
    )

    # 12. Application Screenshots
    story.append(PageBreak())
    story.append(Paragraph("9. Live Application Screenshots", styles["h1"]))
    story.append(
        Paragraph(
            "All screenshots below were captured directly from the running Streamlit application executing against the validated "
            "dataset and saved Joblib models.",
            styles["body"],
        )
    )

    screenshot_specs: List[Tuple[str, str]] = [
        ("dashboard.png", "Figure 1: Page 1 — Home / Dashboard displaying KPI metrics, grade distribution, and dataset summary."),
        ("prediction_form.png", "Figure 2: Page 2 — Student Performance Prediction input form organized into Academic, Attendance, Support, and Travel sections."),
        ("prediction.png", "Figure 3: Page 2 — Prediction output showing 0–20 gauge indicator, pass-threshold interpretation, associated factors, and study recommendations."),
        ("dataset_analysis.png", "Figure 4: Page 3 — Dataset Analysis page presenting interactive Plotly exploratory visualizations."),
        ("model_performance.png", "Figure 5: Page 4 — Model Performance page comparing Early and Midterm pipelines, metrics, actual vs. predicted plot, and permutation importance."),
    ]

    for fname, caption in screenshot_specs:
        img_path = screenshots_dir / fname
        if img_path.exists():
            img_flow = _scaled_image(img_path, max_width=content_width, max_height=3.4 * inch)
            story.append(KeepTogether([img_flow, Paragraph(caption, styles["caption"])]))
        else:
            story.append(
                Paragraph(
                    f"[Missing screenshot: {img_path} — Capture before final PDF export]",
                    styles["caption"],
                )
            )

    # 13, 14, 15. Conclusion, Limitations & Future Scope, Run Instructions
    story.append(Paragraph("10. Conclusion", styles["h1"]))
    story.append(
        Paragraph(
            "The Smart Student Performance Prediction System demonstrates how transparent, ethical Machine Learning can "
            "translate student study, attendance, and support indicators into actionable academic insights. Separating Early "
            "and Midterm prediction stages reveals an authentic, instructive contrast: pre-exam behavioral indicators yield "
            f"an Early test R² of {early['best_test_metrics']['R2']:.4f} (MAE {early['best_test_metrics']['MAE']:.2f}), whereas "
            f"adding Period 1 and 2 exam grades boosts Midterm test R² to {midterm['best_test_metrics']['R2']:.4f} "
            f"(MAE {midterm['best_test_metrics']['MAE']:.2f}).",
            styles["body"],
        )
    )

    story.append(Paragraph("11. Limitations & Future Scope", styles["h1"]))
    limits = [
        "Dataset Size & Scope: Trained on 395 Mathematics records from two Portuguese secondary schools; broader multi-school validation is needed before deployment elsewhere.",
        "Zero-Score Outliers: 38 zero G3 scores reflect exam absence or dropout dynamics that elevate regression RMSE.",
        "Non-Causal Estimates: Observational feature associations guide supportive advising but do not prove causation.",
        "Future Work: Cohort calibration across multiple academic terms, batch CSV scoring for educators, and localized confidence intervals.",
    ]
    for lim in limits:
        story.append(Paragraph(f"• {lim}", styles["bullet"]))

    story.append(
        KeepTogether(
            [
                Paragraph("12. Instructions for Running the Project", styles["h1"]),
                Paragraph(
                    "1. Install required packages: <font face='Courier'>pip install -r requirements.txt</font><br/>"
                    "2. Train and evaluate pipelines (optional if models exist): <font face='Courier'>python -m src.train_model</font><br/>"
                    "3. Run the automated test suite: <font face='Courier'>pytest -v</font><br/>"
                    "4. Launch the Streamlit web application: <font face='Courier'>streamlit run app.py</font>",
                    styles["code"],
                ),
            ]
        )
    )

    doc.build(story, onFirstPage=_add_page_footer, onLaterPages=_add_page_footer)
    return output_pdf_path


if __name__ == "__main__":
    out_path = generate_project_report()
    print(f"Generated PDF report at: {out_path}")
