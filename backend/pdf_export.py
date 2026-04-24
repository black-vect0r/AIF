"""PDF export helpers for feedback-analysis output."""

from __future__ import annotations

import io
from typing import Any


def _plain_text(value: Any) -> str:
    text = str(value or "")
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "“": '"',
        "”": '"',
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return " ".join(text.split())


def feedback_analysis_to_pdf_bytes(analysis: dict[str, Any]) -> bytes:
    """Render a feedback analysis payload into a simple multi-page PDF."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    left = 40
    top = height - 40
    bottom = 40
    font_size = 10
    line_gap = 14
    y = top

    def write_line(line: str = ""):
        nonlocal y
        content = line or " "
        while content:
            max_chars = max(1, int((width - (left * 2)) / (font_size * 0.52)))
            chunk = content[:max_chars]
            if y < bottom:
                c.showPage()
                c.setFont("Helvetica", font_size)
                y = top
            c.drawString(left, y, chunk)
            y -= line_gap
            content = content[max_chars:]

    c.setTitle("Feedback Bias Analysis")
    c.setFont("Helvetica-Bold", 14)
    c.drawString(left, y, "Performance Review Bias Analysis")
    y -= 24
    c.setFont("Helvetica", font_size)

    summary = analysis.get("summary", {})
    context = analysis.get("input_context", {})
    rewrite = analysis.get("rewrite", {})
    flagged = analysis.get("flagged_phrases", [])
    categories = analysis.get("detected_categories", [])
    coaching = analysis.get("coaching_tips", {})
    guardrails = analysis.get("guardrails", [])

    lines: list[str] = [
        "Snapshot",
        f"Role: {_plain_text(context.get('role', 'N/A'))}",
        f"Level: {_plain_text(context.get('level', 'N/A'))}",
        f"Project Type: {_plain_text(context.get('project_type', 'N/A'))}",
        f"Bias Score: {_plain_text(summary.get('bias_score', 'N/A'))}/100",
        f"Fairness Label: {_plain_text(summary.get('fairness_label', 'N/A'))}",
        f"Risk Level: {_plain_text(summary.get('risk_level', 'N/A'))}",
        f"Evidence Quality: {_plain_text(summary.get('evidence_quality', 'N/A'))}",
        f"Summary: {_plain_text(summary.get('summary_blurb', ''))}",
        "",
        "Flagged Phrases",
    ]

    if flagged:
        for item in flagged:
            lines.append(
                f"- {_plain_text(item.get('phrase', ''))} | {_plain_text(item.get('category_label', ''))} | "
                f"{_plain_text(item.get('severity', ''))}"
            )
            lines.append(f"  Why: {_plain_text(item.get('reason', ''))}")
    else:
        lines.append("- No lexicon phrases were flagged.")

    lines.extend(["", "Detected Categories"])
    if categories:
        for item in categories:
            lines.append(
                f"- {_plain_text(item.get('label', ''))}: {_plain_text(item.get('why_it_matters', ''))}"
            )
    else:
        lines.append("- No specific bias categories were detected.")

    lines.extend(
        [
            "",
            "Suggested Rewrite",
            _plain_text(rewrite.get("manager_ready_feedback", "")),
            "",
            "Employee Growth Version",
            _plain_text(rewrite.get("employee_growth_version", "")),
            "",
            "SMART Goals",
        ]
    )
    for goal in rewrite.get("smart_goals", []):
        lines.append(f"- {_plain_text(goal)}")

    lines.extend(["", "Manager Coaching"])
    for tip in coaching.get("manager", []):
        lines.append(f"- {_plain_text(tip)}")

    lines.extend(["", "Employee Coaching"])
    for tip in coaching.get("employee", []):
        lines.append(f"- {_plain_text(tip)}")

    lines.extend(["", "Calibration Tips"])
    for tip in coaching.get("calibration", []):
        lines.append(f"- {_plain_text(tip)}")

    lines.extend(["", "Guardrails"])
    for note in guardrails:
        lines.append(f"- {_plain_text(note)}")

    for line in lines:
        write_line(line)

    c.save()
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
