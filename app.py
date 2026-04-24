"""
Reframe Review

Hackathon-friendly Streamlit app for:
- detecting potential bias patterns in performance-review feedback
- rewriting comments in a standardized, actionable format
- generating coaching tips and development goals
- benchmarking on a synthetic dataset

Run: streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from backend.doc_extractor import extract_text_from_pdf, extract_text_from_txt
from backend.feedback_data import (
    get_bias_lexicon,
    get_competency_taxonomy,
    get_dataset_summary,
    get_feedback_dataset,
    get_gold_standard_examples,
)
from backend.feedback_engine import (
    analyze_feedback,
    chat_with_feedback_coach,
    generate_report,
    is_api_configured,
)
from backend.feedback_evaluator import format_eval_report, run_full_evaluation
from backend.pdf_export import feedback_analysis_to_pdf_bytes


@st.cache_data(show_spinner=False)
def load_dataset() -> list[dict[str, Any]]:
    return get_feedback_dataset()


@st.cache_data(show_spinner=False)
def load_dataset_df() -> pd.DataFrame:
    return pd.DataFrame(load_dataset())


@st.cache_data(show_spinner=False)
def load_bias_lexicon() -> dict[str, dict[str, Any]]:
    return get_bias_lexicon()


@st.cache_data(show_spinner=False)
def load_competencies() -> dict[str, dict[str, Any]]:
    return get_competency_taxonomy()


@st.cache_data(show_spinner=False)
def load_examples() -> list[dict[str, str]]:
    return get_gold_standard_examples()


st.set_page_config(
    page_title="Reframe Review",
    page_icon="RR",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;600&display=swap');

    :root {
        --bg: #f7f1e8;
        --card: rgba(255, 250, 244, 0.84);
        --ink: #1f1a17;
        --muted: #6e6259;
        --line: rgba(76, 57, 41, 0.16);
        --accent: #c75d3b;
        --accent-soft: #f6d5c8;
        --ok: #2f7d5d;
        --warn: #c58519;
        --danger: #b23b32;
    }

    .stApp {
        font-family: 'IBM Plex Sans', sans-serif;
        color: var(--ink);
        background:
            radial-gradient(circle at top right, rgba(199, 93, 59, 0.14), transparent 32%),
            radial-gradient(circle at top left, rgba(47, 125, 93, 0.10), transparent 28%),
            linear-gradient(180deg, #fbf7f1 0%, #f7f1e8 100%);
    }

    [data-testid='stSidebar'] { display: none !important; }
    [data-testid='collapsedControl'] { display: none !important; }

    .hero {
        background: linear-gradient(135deg, rgba(255,255,255,0.88), rgba(249, 237, 227, 0.72));
        border: 1px solid var(--line);
        border-radius: 24px;
        padding: 1.8rem 1.6rem;
        box-shadow: 0 18px 50px rgba(71, 48, 31, 0.10);
        margin-bottom: 1rem;
    }

    .hero-kicker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.82rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 0.6rem;
    }

    .hero h1 {
        font-family: 'DM Serif Display', serif;
        font-size: 3rem;
        line-height: 1;
        margin: 0;
        color: var(--ink);
    }

    .hero p {
        color: var(--muted);
        font-size: 1.02rem;
        margin: 0.7rem 0 0 0;
        max-width: 68rem;
    }

    .pill-row {
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-top: 1rem;
    }

    .pill {
        display: inline-block;
        padding: 0.42rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        border: 1px solid var(--line);
        background: rgba(255,255,255,0.65);
        color: var(--ink);
    }

    .status-ok { color: var(--ok); border-color: rgba(47,125,93,0.22); }
    .status-warn { color: var(--warn); border-color: rgba(197,133,25,0.22); }

    .metric-card {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1rem 1rem 0.9rem 1rem;
        min-height: 110px;
        box-shadow: 0 10px 28px rgba(71, 48, 31, 0.06);
    }

    .metric-label {
        font-size: 0.76rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--muted);
        font-family: 'IBM Plex Mono', monospace;
    }

    .metric-value {
        font-family: 'DM Serif Display', serif;
        font-size: 2rem;
        margin-top: 0.4rem;
        color: var(--ink);
    }

    .metric-sub {
        color: var(--muted);
        font-size: 0.92rem;
        margin-top: 0.35rem;
    }

    .section-card {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 1.1rem 1.1rem 0.9rem 1.1rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 10px 28px rgba(71, 48, 31, 0.05);
    }

    .flag-card {
        background: rgba(255,255,255,0.8);
        border: 1px solid var(--line);
        border-left: 5px solid var(--accent);
        border-radius: 16px;
        padding: 0.95rem 1rem;
        margin-bottom: 0.7rem;
    }

    .flag-phrase {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.92rem;
        color: var(--ink);
        font-weight: 600;
    }

    .flag-meta {
        color: var(--muted);
        font-size: 0.88rem;
        margin-top: 0.3rem;
    }

    .rewrite-box {
        border-radius: 18px;
        padding: 1rem 1rem 0.85rem 1rem;
        border: 1px solid var(--line);
        background: rgba(255,255,255,0.72);
        margin-bottom: 0.8rem;
    }

    .rewrite-box h4 {
        margin: 0 0 0.5rem 0;
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--muted);
        font-family: 'IBM Plex Mono', monospace;
    }

    .tip-chip {
        display: inline-block;
        margin: 0.2rem 0.3rem 0.2rem 0;
        padding: 0.35rem 0.55rem;
        background: var(--accent-soft);
        border-radius: 999px;
        font-size: 0.78rem;
        color: #6e3e2e;
    }
</style>
""",
    unsafe_allow_html=True,
)


if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "report" not in st.session_state:
    st.session_state.report = None
if "feedback_text" not in st.session_state:
    st.session_state.feedback_text = ""
if "eval_result" not in st.session_state:
    st.session_state.eval_result = None
if "timings" not in st.session_state:
    st.session_state.timings = {}
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


def _record_label(record: dict[str, Any]) -> str:
    categories = ", ".join(record.get("expected_categories", [])) or "no category"
    return (
        f"{record['record_id']} | {record['gold_label']} | {record['role']} | "
        f"{record['level']} | {categories}"
    )


def _metric_card(label: str, value: str, sub: str = "") -> str:
    return (
        '<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        "</div>"
    )


def _summary_color(risk_level: str) -> str:
    mapping = {
        "LOW": "#2f7d5d",
        "MODERATE": "#c58519",
        "HIGH": "#c75d3b",
        "SEVERE": "#b23b32",
    }
    return mapping.get(str(risk_level).upper(), "#6e6259")


dataset = load_dataset()
dataset_df = load_dataset_df()
lexicon = load_bias_lexicon()
competencies = load_competencies()
gold_examples = load_examples()
dataset_summary = get_dataset_summary()


mode_text = "LLM-enhanced mode" if is_api_configured() else "Grounded local mode"
mode_class = "status-ok" if is_api_configured() else "status-warn"

st.markdown(
    f"""
<div class="hero">
    <div class="hero-kicker">Bias Detection and Feedback Refinement Tool</div>
    <h1>Reframe Review</h1>
    <p>
        Audit performance-review comments for potential bias patterns, vague phrasing, and low-evidence language.
        Rewrite them into clear, measurable feedback with coaching notes, benchmark the detector on synthetic data,
        and keep the whole demo fast enough for a hackathon.
    </p>
    <div class="pill-row">
        <span class="pill {mode_class}">{mode_text}</span>
        <span class="pill">72 synthetic review comments</span>
        <span class="pill">Bias lexicon + guardrails + rewrite coaching</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


tab_analyze, tab_chat, tab_benchmark, tab_dataset, tab_guide = st.tabs(
    [
        "Analyze Feedback",
        "Feedback Coach",
        "Benchmark",
        "Synthetic Dataset",
        "Bias Guide",
    ]
)


with tab_analyze:
    input_col, result_col = st.columns([0.95, 1.05], gap="large")

    with input_col:
        st.markdown("### Input Review Feedback")
        input_method = st.radio(
            "Choose an input method",
            ["Use synthetic sample", "Upload PDF/TXT", "Paste manually"],
            horizontal=True,
        )

        selected_record: dict[str, Any] | None = None
        feedback_text = ""
        metadata: dict[str, Any] = {"source": input_method}

        if input_method == "Use synthetic sample":
            label_filter = st.selectbox(
                "Filter by synthetic label",
                ["all", "biased", "low_clarity", "actionable"],
            )
            filtered_records = [
                item for item in dataset if label_filter == "all" or item["gold_label"] == label_filter
            ]
            selected_record = st.selectbox(
                "Pick a synthetic review comment",
                filtered_records,
                format_func=_record_label,
            )
            if selected_record:
                feedback_text = selected_record["feedback_text"]
                metadata.update(
                    {
                        "role": selected_record["role"],
                        "level": selected_record["level"],
                        "project_type": selected_record["project_type"],
                        "meeting": selected_record["meeting"],
                        "source": "synthetic_sample",
                    }
                )
                st.text_area("Selected feedback text", value=feedback_text, height=190, disabled=True)
                st.caption(
                    f"Gold label: {selected_record['gold_label']} | Expected categories: "
                    f"{', '.join(selected_record['expected_categories']) or 'none'}"
                )

        elif input_method == "Upload PDF/TXT":
            uploaded = st.file_uploader(
                "Upload review feedback",
                type=["pdf", "txt"],
                help="Upload a short review note, calibration excerpt, or feedback draft.",
            )
            if uploaded:
                t0 = time.perf_counter()
                if uploaded.name.lower().endswith(".pdf"):
                    feedback_text = extract_text_from_pdf(uploaded)
                else:
                    feedback_text = extract_text_from_txt(uploaded)
                st.session_state.timings["extraction_s"] = round(time.perf_counter() - t0, 2)
                if str(feedback_text).startswith("[ERROR]"):
                    st.error(feedback_text)
                    feedback_text = ""
                else:
                    st.success(f"Extracted {len(feedback_text)} characters from {uploaded.name}")

        else:
            feedback_text = st.text_area(
                "Paste feedback text",
                value=st.session_state.feedback_text if st.session_state.feedback_text else "",
                height=220,
                placeholder="Example: She handled the steering meeting well, but the recommendation came late and the next steps were unclear...",
            )

        st.markdown("### Review Context")
        if input_method == "Use synthetic sample" and selected_record:
            st.markdown(f"- **Role:** {metadata.get('role', 'N/A')}")
            st.markdown(f"- **Level:** {metadata.get('level', 'N/A')}")
            st.markdown(f"- **Project Type:** {metadata.get('project_type', 'N/A')}")
            st.markdown(f"- **Meeting / Context:** {metadata.get('meeting', 'N/A')}")
        else:
            role_col, level_col = st.columns(2)
            with role_col:
                metadata["role"] = st.text_input("Role", placeholder="Product Manager")
            with level_col:
                metadata["level"] = st.selectbox(
                    "Level",
                    ["", "Analyst", "Senior Analyst", "Lead", "Manager", "Senior Manager"],
                )
            project_col, meeting_col = st.columns(2)
            with project_col:
                metadata["project_type"] = st.text_input(
                    "Project Type",
                    placeholder="Client onboarding refresh",
                )
            with meeting_col:
                metadata["meeting"] = st.text_input(
                    "Meeting / Context",
                    placeholder="Steering committee",
                )

        if feedback_text:
            if st.button("Analyze Feedback", type="primary", use_container_width=True):
                with st.spinner("Auditing the feedback for bias patterns, clarity, and coaching actions..."):
                    if input_method != "Upload PDF/TXT":
                        st.session_state.timings["extraction_s"] = 0.0
                    t0 = time.perf_counter()
                    st.session_state.analysis = analyze_feedback(feedback_text, metadata=metadata)
                    st.session_state.timings["analysis_s"] = round(time.perf_counter() - t0, 2)
                    st.session_state.feedback_text = feedback_text
                    st.session_state.report = None
                    st.session_state.timings["report_s"] = None
                st.rerun()

    with result_col:
        analysis = st.session_state.analysis
        if analysis and "error" not in analysis:
            summary = analysis["summary"]
            flagged = analysis.get("flagged_phrases", [])
            categories = analysis.get("detected_categories", [])
            rewrite = analysis.get("rewrite", {})
            context = analysis.get("input_context", {})
            coaching = analysis.get("coaching_tips", {})
            strengths = analysis.get("strengths", [])
            evidence = analysis.get("evidence_quality", {})

            score = summary.get("bias_score", 0)
            score_color = _summary_color(summary.get("risk_level", "LOW"))

            st.markdown("### Bias Audit Snapshot")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(
                    _metric_card("Bias Score", f"{score}/100", summary.get("summary_blurb", "")),
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    _metric_card("Fairness Label", summary.get("fairness_label", "N/A"), f"Risk: {summary.get('risk_level', 'N/A')}"),
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    _metric_card(
                        "Evidence Quality",
                        summary.get("evidence_quality", "N/A"),
                        f"Confidence: {summary.get('confidence', 0)}/100",
                    ),
                    unsafe_allow_html=True,
                )

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=score,
                    number={"suffix": "/100", "font": {"color": score_color}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": score_color},
                        "bgcolor": "rgba(255,255,255,0)",
                        "steps": [
                            {"range": [0, 20], "color": "#dcefe3"},
                            {"range": [20, 45], "color": "#f3e6c5"},
                            {"range": [45, 70], "color": "#f5d0c3"},
                            {"range": [70, 100], "color": "#edc0bc"},
                        ],
                    },
                )
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#1f1a17"},
                height=250,
                margin=dict(t=20, b=10, l=20, r=20),
            )
            st.plotly_chart(fig, use_container_width=True)

            timing_bits = []
            if st.session_state.timings.get("extraction_s") is not None:
                timing_bits.append(f"Extraction: {st.session_state.timings.get('extraction_s')}s")
            if st.session_state.timings.get("analysis_s") is not None:
                timing_bits.append(f"Analysis: {st.session_state.timings.get('analysis_s')}s")
            if st.session_state.timings.get("report_s") is not None:
                timing_bits.append(f"Report: {st.session_state.timings.get('report_s')}s")
            if timing_bits:
                st.caption(" | ".join(timing_bits))

            st.markdown("### Context and Guardrails")
            st.markdown(f"- **Role:** {context.get('role', 'Not provided')}")
            st.markdown(f"- **Level:** {context.get('level', 'Not provided')}")
            st.markdown(f"- **Project Type:** {context.get('project_type', 'Not provided')}")
            st.markdown(f"- **Meeting / Context:** {context.get('meeting', 'Not provided')}")
            st.markdown(
                f"- **Analysis Mode:** {'LLM-enriched' if context.get('llm_enhanced') else 'Grounded local'}"
            )
            for note in analysis.get("guardrails", []):
                st.warning(note)

            st.markdown("### Flagged Phrases")
            if flagged:
                for item in flagged:
                    st.markdown(
                        f"""
<div class="flag-card">
    <div class="flag-phrase">{item['phrase']}</div>
    <div class="flag-meta"><strong>{item['category_label']}</strong> · {item['severity']} severity</div>
    <div class="flag-meta">{item['reason']}</div>
    <div class="flag-meta"><strong>Safer direction:</strong> {item['safer_alternative']}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No direct lexicon phrases were flagged. The main issue, if any, is likely clarity rather than overt bias wording.")

            if categories:
                st.markdown("### Category Breakdown")
                cat_df = pd.DataFrame(
                    [
                        {
                            "Category": item["label"],
                            "Severity": item["severity_score"],
                            "Why it matters": item["why_it_matters"],
                        }
                        for item in categories
                    ]
                )
                bar = px.bar(
                    cat_df,
                    x="Severity",
                    y="Category",
                    orientation="h",
                    text="Severity",
                    color="Severity",
                    color_continuous_scale=["#f3d9d1", "#c75d3b", "#922f29"],
                )
                bar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    coloraxis_showscale=False,
                    margin=dict(t=10, b=10, l=10, r=10),
                    height=280,
                )
                st.plotly_chart(bar, use_container_width=True)
                for item in categories:
                    st.markdown(
                        f"- **{item['label']}**: {item['why_it_matters']} "
                        f"Rewrite principle: {item['rewrite_principle']}"
                    )

            st.markdown("### Suggested Rewrite")
            st.markdown(
                f"""
<div class="rewrite-box">
    <h4>Manager-Ready Feedback</h4>
    <div>{rewrite.get('manager_ready_feedback', 'N/A')}</div>
</div>
""",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
<div class="rewrite-box">
    <h4>Employee Growth Version</h4>
    <div>{rewrite.get('employee_growth_version', 'N/A')}</div>
</div>
""",
                unsafe_allow_html=True,
            )

            st.markdown("### Development Goals")
            for goal in rewrite.get("smart_goals", []):
                st.markdown(f"- {goal}")

            if strengths:
                st.markdown("### Useful Signals Already Present")
                for item in strengths:
                    st.markdown(f"- {item}")

            st.markdown("### Coaching Notes")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Manager**")
                for tip in coaching.get("manager", []):
                    st.markdown(f"- {tip}")
            with c2:
                st.markdown("**Employee**")
                for tip in coaching.get("employee", []):
                    st.markdown(f"- {tip}")
            with c3:
                st.markdown("**Calibration**")
                for tip in coaching.get("calibration", []):
                    st.markdown(f"- {tip}")

            st.markdown("### Evidence Readiness")
            st.markdown(f"- **Evidence score:** {evidence.get('score', 0)}/100")
            st.markdown(f"- **Evidence note:** {evidence.get('note', 'N/A')}")
            if analysis.get("input_context", {}).get("pii_redactions"):
                st.markdown(
                    f"- **PII redactions:** {', '.join(analysis['input_context']['pii_redactions'])}"
                )

            if not st.session_state.report:
                if st.button("Generate Shareable Report", use_container_width=True):
                    with st.spinner("Generating a markdown report for sharing..."):
                        t0 = time.perf_counter()
                        st.session_state.report = generate_report(analysis)
                        st.session_state.timings["report_s"] = round(time.perf_counter() - t0, 2)
                    st.rerun()
            else:
                with st.expander("Shareable Markdown Report", expanded=False):
                    st.markdown(st.session_state.report)

            st.markdown("---")
            d1, d2, d3 = st.columns(3)
            with d1:
                try:
                    pdf_bytes = feedback_analysis_to_pdf_bytes(analysis)
                    st.download_button(
                        "Download PDF",
                        pdf_bytes,
                        "feedback_bias_analysis.pdf",
                        "application/pdf",
                    )
                except Exception:
                    st.error("PDF export is unavailable. Check reportlab installation.")
            with d2:
                if st.session_state.report:
                    st.download_button(
                        "Download Markdown",
                        st.session_state.report,
                        "feedback_bias_report.md",
                        "text/markdown",
                    )
            with d3:
                st.download_button(
                    "Download JSON",
                    json.dumps(analysis, indent=2),
                    "feedback_bias_analysis.json",
                    "application/json",
                )

        elif analysis and "error" in analysis:
            st.error(analysis["error"])
        else:
            st.info("Choose a sample, upload a note, or paste feedback text and then run the audit.")


with tab_chat:
    st.markdown("### Feedback Coach")
    st.markdown(
        "Ask for rewrites, category explanations, calibration advice, or ways to turn weak comments into measurable goals."
    )

    if st.button("Clear Chat", use_container_width=False):
        st.session_state.chat_messages = []
        st.rerun()

    for item in st.session_state.chat_messages:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    prompt = st.chat_input("Try: Rewrite this for a calibration doc, What is the main bias signal here, or Give me manager coaching tips.")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Coaching against the current analysis..."):
                answer = chat_with_feedback_coach(
                    prompt,
                    analysis=st.session_state.analysis,
                    feedback_text=st.session_state.feedback_text,
                    chat_history=st.session_state.chat_messages,
                )
                st.markdown(answer)
        st.session_state.chat_messages.append({"role": "assistant", "content": answer})

    if not st.session_state.analysis:
        st.info("Run an analysis first so the coach can answer with grounded context.")


with tab_benchmark:
    st.markdown("### Synthetic Benchmark")
    st.markdown(
        "Run the detector on the full synthetic dataset to see label accuracy, biased-case precision/recall, and category detection rates."
    )

    if st.button("Run Benchmark on 72 Synthetic Comments", type="primary", use_container_width=True):
        with st.spinner("Running deterministic benchmark across the synthetic dataset..."):
            st.session_state.eval_result = run_full_evaluation(dataset)
        st.rerun()

    if st.session_state.eval_result:
        ev = st.session_state.eval_result
        overall = ev["overall_accuracy"]
        meets = ev["meets_80_target"]
        badge_color = "#2f7d5d" if meets else "#b23b32"

        st.markdown(
            f"""
<div class="section-card" style="border-color:{badge_color};">
    <div class="metric-label">Overall Label Accuracy</div>
    <div class="metric-value" style="color:{badge_color};">{overall}%</div>
    <div class="metric-sub">
        80% target: {'met' if meets else 'not met'} · Bias precision/recall/F1:
        {ev['bias_precision']}% / {ev['bias_recall']}% / {ev['bias_f1']}%
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

        em1, em2, em3 = st.columns(3)
        with em1:
            st.markdown(
                _metric_card("Dataset Size", str(ev["dataset_size"]), "All synthetic review comments"),
                unsafe_allow_html=True,
            )
        with em2:
            st.markdown(
                _metric_card("Biased Precision", f"{ev['bias_precision']}%", "How often a biased prediction is correct"),
                unsafe_allow_html=True,
            )
        with em3:
            st.markdown(
                _metric_card("Biased Recall", f"{ev['bias_recall']}%", "How often biased cases are captured"),
                unsafe_allow_html=True,
            )

        st.markdown("### Confusion Matrix")
        confusion_df = pd.DataFrame(ev["confusion_matrix"]).fillna(0).astype(int).T
        st.dataframe(confusion_df, use_container_width=True)

        st.markdown("### Per-Category Detection")
        category_rows = [
            {"Category": key, "Detection %": value["detection_rate"], "Samples": value["samples"]}
            for key, value in ev.get("per_category", {}).items()
        ]
        if category_rows:
            st.dataframe(pd.DataFrame(category_rows), use_container_width=True, hide_index=True)

        st.markdown("### Hardest Cases")
        for row in ev.get("hardest_cases", []):
            with st.expander(
                f"{row['record_id']} | Gold={row['gold_label']} | Predicted={row['predicted_label']} | Recall={row['category_recall']}%"
            ):
                st.markdown(f"**Text:** {row['feedback_text']}")
                st.markdown(f"**Expected categories:** {', '.join(row['expected_categories']) or 'none'}")
                st.markdown(f"**Predicted categories:** {', '.join(row['predicted_categories']) or 'none'}")
                st.markdown(f"**Predicted rewrite:** {row['predicted_rewrite']}")
                st.markdown(f"**Gold rewrite:** {row['gold_rewrite']}")

        report_md = format_eval_report(ev)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button("Download Benchmark Report", report_md, "benchmark_report.md", "text/markdown")
        with d2:
            st.download_button(
                "Download Benchmark JSON",
                json.dumps(ev, indent=2),
                "benchmark_data.json",
                "application/json",
            )


with tab_dataset:
    st.markdown("### Synthetic Dataset Studio")
    st.markdown(
        "The app ships with a synthetic, anonymized review-feedback dataset spanning biased, low-clarity, and already-actionable comments."
    )

    ds1, ds2, ds3 = st.columns(3)
    with ds1:
        st.markdown(
            _metric_card("Records", str(dataset_summary["total_records"]), "24 biased, 24 low-clarity, 24 actionable"),
            unsafe_allow_html=True,
        )
    with ds2:
        st.markdown(
            _metric_card("Roles", str(dataset_df["role"].nunique()), "Across product, engineering, HR, delivery, and more"),
            unsafe_allow_html=True,
        )
    with ds3:
        st.markdown(
            _metric_card("Project Types", str(dataset_df["project_type"].nunique()), "Used to ground the rewrite context"),
            unsafe_allow_html=True,
        )

    chart_col, role_col = st.columns(2)
    with chart_col:
        label_counts = dataset_df["gold_label"].value_counts().reset_index()
        label_counts.columns = ["Label", "Count"]
        pie = px.pie(
            label_counts,
            names="Label",
            values="Count",
            color="Label",
            color_discrete_map={
                "biased": "#c75d3b",
                "low_clarity": "#c58519",
                "actionable": "#2f7d5d",
            },
        )
        pie.update_layout(height=320, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(pie, use_container_width=True)
    with role_col:
        role_counts = dataset_df["role"].value_counts().reset_index().head(8)
        role_counts.columns = ["Role", "Count"]
        role_fig = px.bar(role_counts, x="Count", y="Role", orientation="h", color="Count", color_continuous_scale=["#f4ddd3", "#c75d3b"])
        role_fig.update_layout(
            coloraxis_showscale=False,
            height=320,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(role_fig, use_container_width=True)

    st.markdown("### Browse Records")
    filter_cols = st.columns(3)
    with filter_cols[0]:
        label_filter = st.selectbox("Label", ["all"] + sorted(dataset_df["gold_label"].unique().tolist()), key="dataset_label_filter")
    with filter_cols[1]:
        role_filter = st.selectbox("Role", ["all"] + sorted(dataset_df["role"].unique().tolist()), key="dataset_role_filter")
    with filter_cols[2]:
        level_filter = st.selectbox("Level", ["all"] + sorted(dataset_df["level"].unique().tolist()), key="dataset_level_filter")

    filtered_df = dataset_df.copy()
    if label_filter != "all":
        filtered_df = filtered_df[filtered_df["gold_label"] == label_filter]
    if role_filter != "all":
        filtered_df = filtered_df[filtered_df["role"] == role_filter]
    if level_filter != "all":
        filtered_df = filtered_df[filtered_df["level"] == level_filter]

    st.dataframe(
        filtered_df[
            ["record_id", "gold_label", "role", "level", "project_type", "target_competency", "feedback_text"]
        ],
        use_container_width=True,
        hide_index=True,
    )

    record_id = st.selectbox("Inspect one record", filtered_df["record_id"].tolist())
    selected = filtered_df[filtered_df["record_id"] == record_id].iloc[0].to_dict()
    st.markdown("### Record Preview")
    st.markdown(f"- **Feedback text:** {selected['feedback_text']}")
    st.markdown(f"- **Gold label:** {selected['gold_label']}")
    st.markdown(f"- **Expected categories:** {', '.join(selected['expected_categories']) or 'none'}")
    st.markdown(f"- **Gold rewrite:** {selected['gold_rewrite']}")

    csv_bytes = dataset_df.to_csv(index=False).encode("utf-8")
    j1, j2 = st.columns(2)
    with j1:
        st.download_button("Download Dataset CSV", csv_bytes, "synthetic_feedback_dataset.csv", "text/csv")
    with j2:
        st.download_button(
            "Download Dataset JSON",
            json.dumps(dataset, indent=2),
            "synthetic_feedback_dataset.json",
            "application/json",
        )


with tab_guide:
    st.markdown("### Bias Patterns and Guardrails")
    st.markdown(
        "The detector treats feedback as review-quality coaching, not as a legal decision engine. It surfaces potential bias signals, vague wording, and missing evidence."
    )

    st.markdown("### Standardized Feedback Format")
    st.markdown("- **Situation:** Name the meeting, workstream, or document where the behavior happened.")
    st.markdown("- **Behavior:** Describe what was observed, without personality labels.")
    st.markdown("- **Impact:** Explain why it mattered for the team, stakeholder, or outcome.")
    st.markdown("- **Next Step:** Give one measurable action and one time frame.")

    st.markdown("### Bias Lexicon")
    for category_id, info in lexicon.items():
        with st.expander(info["label"], expanded=False):
            st.markdown(f"**What it flags:** {info['description']}")
            st.markdown(f"**Why it matters:** {info['why_it_matters']}")
            st.markdown(f"**Rewrite principle:** {info['rewrite_principle']}")
            st.markdown("**Common phrases:**")
            for phrase in info.get("phrases", []):
                st.markdown(
                    f"- `{phrase['surface']}` -> {phrase['reason']} | Safer direction: {phrase['alternative']}"
                )

    st.markdown("### Competency Taxonomy")
    for competency_id, info in competencies.items():
        with st.expander(info["label"], expanded=False):
            st.markdown(f"**Rewrite focus:** {info['rewrite_focus']}")
            st.markdown(f"**Keywords:** {', '.join(info['keywords'])}")
            st.markdown("**Goal templates:**")
            for goal in info["goal_templates"]:
                st.markdown(f"- {goal}")

    st.markdown("### Gold Standard Rewrite Examples")
    for item in gold_examples:
        st.markdown(
            f"""
<div class="section-card">
    <div class="metric-label">{item['issue']}</div>
    <p><strong>Original:</strong> {item['original']}</p>
    <p><strong>Rewrite:</strong> {item['rewrite']}</p>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("### Guardrails")
    st.markdown("- Redact names, email addresses, phone numbers, and employee IDs before sharing or storing feedback text.")
    st.markdown("- Treat outputs as coaching support, not as the sole basis for promotion, pay, or termination decisions.")
    st.markdown("- Remove references to parenthood, appearance, or other protected traits from review documentation.")
    st.markdown("- If the comment is vague, collect more evidence before using it in calibration.")
    st.markdown("- Keep the final wording tied to role expectations, business impact, and measurable next steps.")

    st.markdown("### Data Preparation Notes")
    st.markdown("- Synthetic dataset size: 72 comments")
    st.markdown("- Balanced across: biased, low-clarity, and actionable examples")
    st.markdown("- Metadata included: role, level, project type, meeting context, target competency")
    st.markdown("- Purpose: demo, benchmarking, and rewrite-quality grounding without real employee data")
