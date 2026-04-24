"""Benchmark helpers for the synthetic review-feedback dataset."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

from backend.feedback_data import get_feedback_dataset
from backend.feedback_engine import analyze_feedback_local


def _normalize_label(label: str) -> str:
    value = str(label or "").strip().upper()
    if value in {"ACTIONABLE", "LOW_CLARITY"}:
        return value
    if value in {"MIXED", "POTENTIAL_BIAS"}:
        return "BIASED"
    if value == "BIASED":
        return value
    return "ACTIONABLE"


def _gold_to_label(label: str) -> str:
    value = str(label or "").strip().lower()
    if value == "low_clarity":
        return "LOW_CLARITY"
    if value == "actionable":
        return "ACTIONABLE"
    return "BIASED"


def evaluate_record(record: dict[str, Any]) -> dict[str, Any]:
    analysis = analyze_feedback_local(
        record["feedback_text"],
        metadata={
            "role": record.get("role"),
            "level": record.get("level"),
            "project_type": record.get("project_type"),
            "meeting": record.get("meeting"),
            "source": "synthetic_benchmark",
        },
    )
    predicted_label = _normalize_label(analysis.get("summary", {}).get("fairness_label", ""))
    gold_label = _gold_to_label(record.get("gold_label", ""))
    predicted_categories = {item["category_id"] for item in analysis.get("detected_categories", [])}
    expected_categories = set(record.get("expected_categories", []))

    category_hits = expected_categories.intersection(predicted_categories)
    if not expected_categories and not predicted_categories:
        category_recall = 100.0
    elif expected_categories:
        category_recall = round((len(category_hits) / len(expected_categories)) * 100, 1)
    else:
        category_recall = 0.0

    return {
        "record_id": record["record_id"],
        "role": record["role"],
        "level": record["level"],
        "project_type": record["project_type"],
        "gold_label": gold_label,
        "predicted_label": predicted_label,
        "label_match": predicted_label == gold_label,
        "expected_categories": sorted(expected_categories),
        "predicted_categories": sorted(predicted_categories),
        "category_recall": category_recall,
        "bias_score": analysis.get("summary", {}).get("bias_score", 0),
        "flagged_count": len(analysis.get("flagged_phrases", [])),
        "feedback_text": record["feedback_text"],
        "gold_rewrite": record["gold_rewrite"],
        "predicted_rewrite": analysis.get("rewrite", {}).get("manager_ready_feedback", ""),
        "summary_blurb": analysis.get("summary", {}).get("summary_blurb", ""),
    }


def run_full_evaluation(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    dataset = records if records is not None else get_feedback_dataset()
    per_record = [evaluate_record(record) for record in dataset]

    total = len(per_record)
    correct = sum(1 for row in per_record if row["label_match"])
    overall_accuracy = round((correct / total) * 100, 1) if total else 0.0

    gold_bias = sum(1 for row in per_record if row["gold_label"] == "BIASED")
    pred_bias = sum(1 for row in per_record if row["predicted_label"] == "BIASED")
    true_bias = sum(1 for row in per_record if row["gold_label"] == "BIASED" and row["predicted_label"] == "BIASED")

    precision = round((true_bias / pred_bias) * 100, 1) if pred_bias else 0.0
    recall = round((true_bias / gold_bias) * 100, 1) if gold_bias else 0.0
    f1 = round((2 * precision * recall / (precision + recall)), 1) if precision and recall else 0.0

    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    per_category_hits: dict[str, int] = Counter()
    per_category_total: dict[str, int] = Counter()
    label_counts: dict[str, int] = Counter()

    for row in per_record:
        confusion[row["gold_label"]][row["predicted_label"]] += 1
        label_counts[row["gold_label"]] += 1
        for category in row["expected_categories"]:
            per_category_total[category] += 1
            if category in row["predicted_categories"]:
                per_category_hits[category] += 1

    per_category = {}
    for category, total_count in per_category_total.items():
        per_category[category] = {
            "detection_rate": round((per_category_hits[category] / total_count) * 100, 1) if total_count else 0.0,
            "samples": total_count,
        }

    hardest_cases = sorted(
        per_record,
        key=lambda row: (row["label_match"], row["category_recall"], -row["bias_score"]),
    )[:8]

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_size": total,
        "overall_accuracy": overall_accuracy,
        "meets_80_target": overall_accuracy >= 80.0,
        "bias_precision": precision,
        "bias_recall": recall,
        "bias_f1": f1,
        "label_distribution": dict(label_counts),
        "confusion_matrix": {gold: dict(preds) for gold, preds in confusion.items()},
        "per_category": per_category,
        "per_record": per_record,
        "hardest_cases": hardest_cases,
    }


def format_eval_report(eval_result: dict[str, Any]) -> str:
    if "error" in eval_result:
        return f"[ERROR] {eval_result['error']}"

    report = [
        "# Bias Detection Benchmark Report",
        f"**Timestamp:** {eval_result['timestamp']}",
        f"**Synthetic Records Evaluated:** {eval_result['dataset_size']}",
        f"**Overall Label Accuracy:** {eval_result['overall_accuracy']}%",
        f"**80% Target Met:** {'Yes' if eval_result['meets_80_target'] else 'No'}",
        f"**Biased Precision / Recall / F1:** {eval_result['bias_precision']}% / {eval_result['bias_recall']}% / {eval_result['bias_f1']}%",
        "",
        "## Label Distribution",
    ]
    for label, count in eval_result.get("label_distribution", {}).items():
        report.append(f"- {label}: {count}")

    report.extend(["", "## Per-Category Detection"])
    for category, stats in eval_result.get("per_category", {}).items():
        report.append(
            f"- {category}: {stats['detection_rate']}% detection across {stats['samples']} biased examples"
        )

    report.extend(["", "## Hardest Cases"])
    for row in eval_result.get("hardest_cases", []):
        report.append(
            f"- {row['record_id']} | Gold={row['gold_label']} | Predicted={row['predicted_label']} | "
            f"Category Recall={row['category_recall']}% | Text={row['feedback_text']}"
        )

    return "\n".join(report)
