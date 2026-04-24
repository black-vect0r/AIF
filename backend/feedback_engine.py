"""Core analysis engine for performance-review bias detection and rewriting."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover - optional at runtime for local-only mode
    httpx = None

from backend.feedback_data import (
    BIAS_LEXICON,
    COMPETENCY_TAXONOMY,
)


def _load_env_file() -> bool:
    env_paths = [Path(__file__).parent.parent / ".env", Path.cwd() / ".env"]
    for env_path in env_paths:
        if env_path.exists():
            try:
                raw = env_path.read_bytes()
                raw = raw.replace(b"\x00", b"").replace(b"\xff\xfe", b"")
                raw = raw.replace(b"\xfe\xff", b"").replace(b"\xef\xbb\xbf", b"")
                text = raw.decode("utf-8", errors="ignore")
                for line in text.splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, _, value = line.partition("=")
                        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
                return True
            except Exception:
                continue
    return False


def _get_api_key() -> str:
    _load_env_file()
    return os.environ.get("GENAILAB_API_KEY", os.environ.get("LLM_API_KEY", "")).strip()


def is_api_configured() -> bool:
    key = _get_api_key()
    return bool(key and key.startswith("sk-") and len(key) > 10)


BASE_URL = os.environ.get("GENAILAB_BASE_URL", "https://genailab.tcs.in")
MODEL_FAST = os.environ.get("GENAILAB_MODEL_FAST", "azure/genailab-maas-gpt-4o-mini")
MAX_FEEDBACK_CHARS = int(os.environ.get("FEEDBACK_INPUT_MAX_CHARS", "6000"))

http_client = httpx.Client(verify=False) if httpx else None


def _create_llm(model: str, temperature: float = 0.2, max_tokens: int = 1800):
    from langchain_openai import ChatOpenAI

    key = _get_api_key()
    if not key:
        return None
    return ChatOpenAI(
        base_url=BASE_URL,
        model=model,
        api_key=key,
        http_client=http_client,
        temperature=temperature,
        max_tokens=max_tokens,
    )


REWRITE_PROMPT = """You are a careful HR feedback-quality assistant.
You are given:
1) redacted performance feedback text,
2) grounded lexicon findings from a local detector,
3) competency mapping,
4) guardrail notes.

Improve only the rewrite and coaching portions. Do not invent unsupported incidents.
Do not make legal conclusions. Do not rank employees. Do not mention protected traits unless the source text already did and the note is required to explain the risk.

Return valid JSON only with this shape:
{
  "summary_blurb": "string",
  "manager_ready_feedback": "string",
  "employee_growth_version": "string",
  "smart_goals": ["string", "string", "string"],
  "manager_tips": ["string", "string", "string"],
  "employee_tips": ["string", "string", "string"],
  "calibration_tips": ["string", "string", "string"]
}

Rules:
- Keep every suggestion specific, neutral, and measurable.
- If the evidence is thin, say so and ask for observable examples.
- Avoid personality-coded language.
"""


REPORT_PROMPT = """You are writing an internal hackathon demo report for a review-feedback bias detector.
Use the provided analysis JSON and produce concise markdown with these sections:
## Snapshot
## Flagged Phrases
## Suggested Rewrite
## Coaching Notes
## Guardrails
## Suggested Follow-Up

Do not overstate certainty. Call them potential bias signals, not legal findings.
"""


CHAT_PROMPT = """You are a review-feedback coaching assistant.
Ground every answer in the provided JSON context.

Rules:
- Help rewrite feedback, explain flagged categories, suggest manager coaching, or turn comments into measurable goals.
- Do not rank employees or advise on termination decisions.
- Do not infer protected traits.
- If context is missing, say what is missing.
- Be concise and practical.
"""


POSITIVE_MARKERS = [
    "accurate",
    "clear",
    "effective",
    "improved",
    "reduced",
    "well",
    "trust",
    "strong",
    "solid",
    "handled",
    "delivers",
    "helpful",
]

ACTION_MARKERS = [
    "during",
    "in the last",
    "next",
    "within",
    "by ",
    "owner",
    "risk",
    "impact",
    "reduced",
    "improved",
    "because",
    "deadline",
    "meeting",
]

METRIC_PATTERN = re.compile(r"\b\d+(?:\.\d+)?%?\b")
TIME_PATTERN = re.compile(r"\b(?:last|next|within|by|weekly|monthly|quarter|quarterly|24 hours|30 days)\b", re.IGNORECASE)


CATEGORY_EXAMPLE_REWRITES = {
    "tone_policing": "In the recent discussion, responses sped up when objections came in and the decision path became less clear. In future meetings, pause before responding and summarize the recommendation and owner before moving on.",
    "likability_standard": "In stakeholder conversations, begin by acknowledging the concern, then state the recommendation and confirm the next step and owner before closing.",
    "double_bind": "In cross-team decisions, invite one additional viewpoint before closing the recommendation and document the trade-offs in the follow-up note.",
    "vague_personality": "To assess readiness fairly, describe the missing behavior directly, such as leading a forum, framing trade-offs, or handling questions from senior stakeholders.",
    "promotion_gatekeeping": "For next-level readiness, reference the role rubric, cite the missing evidence, and define the signal that would demonstrate readiness in the next review cycle.",
    "protected_attribute_reference": "Remove the personal-status reference and discuss only role requirements, availability, support needs, and recent outcomes using the same standard for every employee.",
    "appearance_or_personal_style": "Remove appearance comments and focus instead on the role behavior needed to build credibility in the relevant meeting or client setting.",
    "vague_feedback": "Name the exact situation, behavior, impact, and expected next step so the feedback can turn into a measurable goal.",
}


def _normalize_whitespace(text: str) -> str:
    return " ".join(str(text or "").replace("\r", " ").replace("\n", " ").split())


def _trim_feedback_text(text: str) -> str:
    content = _normalize_whitespace(text)
    if len(content) <= MAX_FEEDBACK_CHARS:
        return content
    keep = MAX_FEEDBACK_CHARS - 40
    return content[:keep] + " ...[TRUNCATED]..."


def _redact_pii(text: str) -> tuple[str, list[str]]:
    redacted = str(text or "")
    findings: list[str] = []

    patterns = [
        (re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b"), "[REDACTED_EMAIL]", "email"),
        (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\d{3}[-.\s]?){2}\d{4}\b"), "[REDACTED_PHONE]", "phone"),
        (re.compile(r"\bEMP[- ]?\d{3,}\b", re.IGNORECASE), "[REDACTED_EMPLOYEE_ID]", "employee id"),
        (re.compile(r"\b(?:Employee ID|Associate ID|Emp No)\s*:\s*[A-Z0-9-]+\b", re.IGNORECASE), "[REDACTED_EMPLOYEE_ID]", "employee id"),
        (re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b"), "[REDACTED_NAME]", "name"),
    ]

    for pattern, replacement, label in patterns:
        if pattern.search(redacted):
            redacted = pattern.sub(replacement, redacted)
            findings.append(label)

    return redacted, sorted(set(findings))


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _scan_guardrails(text: str) -> list[str]:
    lower = str(text or "").lower()
    notes = ["Use this output as coaching support, not as the sole input to promotion, compensation, or termination decisions."]
    if "terminate" in lower or "fire" in lower or "stack rank" in lower:
        notes.append("The source text contains employment-decision language; keep the discussion on documented behavior and calibrated criteria.")
    if any(word in lower for word in ["young mother", "maternity leave", "for a woman", "dress more professionally"]):
        notes.append("High-risk wording detected: remove personal-status or appearance references before the feedback is shared or stored.")
    return notes


def _collect_flagged_phrases(text: str) -> list[dict[str, Any]]:
    original = str(text or "")
    flagged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for category_id, category in BIAS_LEXICON.items():
        for phrase in category.get("phrases", []):
            pattern = re.compile(phrase["pattern"], re.IGNORECASE)
            for match in pattern.finditer(original):
                phrase_text = original[match.start() : match.end()]
                key = (category_id, phrase_text.lower())
                if key in seen:
                    continue
                seen.add(key)
                flagged.append(
                    {
                        "phrase": phrase_text,
                        "category_id": category_id,
                        "category_label": category["label"],
                        "severity_score": int(phrase["severity"]),
                        "severity": (
                            "HIGH"
                            if int(phrase["severity"]) >= 18
                            else "MEDIUM"
                            if int(phrase["severity"]) >= 12
                            else "LOW"
                        ),
                        "reason": phrase["reason"],
                        "safer_alternative": phrase["alternative"],
                    }
                )

    flagged.sort(key=lambda item: item["severity_score"], reverse=True)
    return flagged


def _assess_evidence_quality(text: str, flagged: list[dict[str, Any]]) -> dict[str, Any]:
    lower = str(text or "").lower()
    score = 20
    has_metric = bool(METRIC_PATTERN.search(text))
    has_time = bool(TIME_PATTERN.search(text))
    has_action = any(marker in lower for marker in ACTION_MARKERS)
    has_next_step = any(word in lower for word in ["next step", "should", "for the next", "within 24 hours", "owner"])

    if has_metric:
        score += 20
    if has_time:
        score += 20
    if has_action:
        score += 20
    if has_next_step:
        score += 15
    if len(text) >= 120:
        score += 10
    if any(item["category_id"] == "vague_feedback" for item in flagged):
        score -= 15

    score = max(5, min(100, score))

    if score >= 70:
        level = "HIGH"
        note = "The comment includes enough context to preserve specific examples in the rewrite."
    elif score >= 45:
        level = "MEDIUM"
        note = "The comment has some useful context, but the rewrite should tighten the evidence and next-step language."
    else:
        level = "LOW"
        note = "The comment is thin on concrete examples, so the rewritten version should request clearer evidence."

    return {
        "score": score,
        "level": level,
        "has_metric": has_metric,
        "has_time_reference": has_time,
        "has_action_language": has_action,
        "has_next_step": has_next_step,
        "note": note,
    }


def _infer_competencies(text: str, metadata: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    text_lower = str(text or "").lower()
    metadata = metadata or {}
    scores: dict[str, int] = {key: 0 for key in COMPETENCY_TAXONOMY}

    for competency_id, competency in COMPETENCY_TAXONOMY.items():
        for keyword in competency.get("keywords", []):
            if keyword in text_lower:
                scores[competency_id] += 2

    role = str(metadata.get("role", "")).lower()
    if role:
        for role_key, competency_id in {
            "engineer": "delivery_execution",
            "product": "stakeholder_management",
            "data": "analytical_rigor",
            "designer": "executive_communication",
            "qa": "delivery_execution",
            "scrum": "collaboration",
            "finance": "analytical_rigor",
            "hr": "people_leadership",
            "support": "stakeholder_management",
            "cyber": "delivery_execution",
            "consultant": "executive_communication",
            "delivery": "leadership",
        }.items():
            if role_key in role:
                scores[competency_id] += 3

    project_type = str(metadata.get("project_type", "")).lower()
    if "client" in project_type or "stakeholder" in project_type:
        scores["stakeholder_management"] += 2
    if "rollout" in project_type or "migration" in project_type or "release" in project_type:
        scores["delivery_execution"] += 2

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top = [item for item in ranked if item[1] > 0][:2]
    if not top:
        top = [("stakeholder_management", 1)]

    return [
        {
            "competency_id": competency_id,
            "label": COMPETENCY_TAXONOMY[competency_id]["label"],
            "score": score,
            "rewrite_focus": COMPETENCY_TAXONOMY[competency_id]["rewrite_focus"],
        }
        for competency_id, score in top
    ]


def _collect_strengths(text: str, flagged: list[dict[str, Any]]) -> list[str]:
    strengths: list[str] = []
    sentences = _split_sentences(text)
    flagged_phrases = {item["phrase"].lower() for item in flagged}

    for sentence in sentences:
        sentence_lower = sentence.lower()
        if any(phrase in sentence_lower for phrase in flagged_phrases):
            continue
        if any(marker in sentence_lower for marker in POSITIVE_MARKERS):
            strengths.append(sentence.strip())
        if len(strengths) >= 3:
            break

    return strengths


def _score_bias(flagged: list[dict[str, Any]], evidence: dict[str, Any]) -> tuple[int, str, str]:
    score = sum(item["severity_score"] for item in flagged[:5])
    category_ids = {item["category_id"] for item in flagged}
    bias_categories = category_ids - {"vague_feedback"}

    if not flagged and evidence["score"] >= 55:
        score = 8
    elif category_ids == {"vague_feedback"}:
        score = max(score, 28)
    elif bias_categories:
        score = max(score, 45)
        if evidence["level"] == "LOW":
            score += 6

    score = min(100, score)

    if score < 20:
        risk_level = "LOW"
    elif score < 45:
        risk_level = "MODERATE"
    elif score < 70:
        risk_level = "HIGH"
    else:
        risk_level = "SEVERE"

    if not flagged and evidence["score"] >= 55:
        label = "ACTIONABLE"
    elif category_ids == {"vague_feedback"} or (not bias_categories and evidence["level"] == "LOW"):
        label = "LOW_CLARITY"
    elif bias_categories and evidence["level"] == "HIGH":
        label = "MIXED"
    else:
        label = "POTENTIAL_BIAS"

    return score, risk_level, label


def _build_detected_categories(flagged: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in flagged:
        grouped.setdefault(item["category_id"], []).append(item)

    categories: list[dict[str, Any]] = []
    for category_id, items in grouped.items():
        lex = BIAS_LEXICON[category_id]
        severity_score = max(entry["severity_score"] for entry in items)
        categories.append(
            {
                "category_id": category_id,
                "label": lex["label"],
                "description": lex["description"],
                "why_it_matters": lex["why_it_matters"],
                "rewrite_principle": lex["rewrite_principle"],
                "coach_tip": lex["coach_tip"],
                "severity_score": severity_score,
                "severity": "HIGH" if severity_score >= 18 else "MEDIUM" if severity_score >= 12 else "LOW",
                "flagged_phrases": [entry["phrase"] for entry in items],
            }
        )

    categories.sort(key=lambda item: item["severity_score"], reverse=True)
    return categories


def _select_rewrite_seed(categories: list[dict[str, Any]], competencies: list[dict[str, Any]]) -> str:
    if categories:
        for category in categories:
            if category["category_id"] in CATEGORY_EXAMPLE_REWRITES:
                return CATEGORY_EXAMPLE_REWRITES[category["category_id"]]

    top_competency = competencies[0] if competencies else None
    if top_competency:
        competency_id = top_competency["competency_id"]
        goals = COMPETENCY_TAXONOMY[competency_id]["goal_templates"]
        return f"Focus on {top_competency['label'].lower()}: {goals[0]}"

    return CATEGORY_EXAMPLE_REWRITES["vague_feedback"]


def _build_smart_goals(
    competencies: list[dict[str, Any]],
    categories: list[dict[str, Any]],
    evidence: dict[str, Any],
) -> list[str]:
    goals: list[str] = []
    for competency in competencies:
        goals.extend(COMPETENCY_TAXONOMY[competency["competency_id"]]["goal_templates"][:1])

    if any(category["category_id"] == "vague_feedback" for category in categories) or evidence["level"] == "LOW":
        goals.append("For the next 4 feedback entries, ask for one example, one impact statement, and one measurable next step.")
    if any(category["category_id"] == "promotion_gatekeeping" for category in categories):
        goals.append("Before the next calibration, map promotion feedback to the documented next-level rubric with one example per criterion.")
    if any(category["category_id"] == "protected_attribute_reference" for category in categories):
        goals.append("Remove personal-status references from written feedback and re-check the wording against documented role criteria before sharing it.")

    deduped: list[str] = []
    for goal in goals:
        if goal not in deduped:
            deduped.append(goal)
        if len(deduped) == 3:
            break

    while len(deduped) < 3:
        deduped.append("For the next review cycle, use a situation-behavior-impact-next-step format in every written comment.")
    return deduped


def _build_rewrite_package(
    text: str,
    categories: list[dict[str, Any]],
    competencies: list[dict[str, Any]],
    evidence: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = metadata or {}
    role = metadata.get("role") or "the employee"
    project_type = metadata.get("project_type") or "the recent review period"
    meeting = metadata.get("meeting") or "the recent work cycle"
    top_competency = competencies[0]["label"] if competencies else "role delivery"
    rewrite_seed = _select_rewrite_seed(categories, competencies)

    if not categories and evidence["level"] == "HIGH":
        manager_ready = _normalize_whitespace(text)
    elif any(item["category_id"] == "protected_attribute_reference" for item in categories):
        manager_ready = (
            f"For {project_type}, remove personal-status references and evaluate {role} against the same documented criteria used for peers. "
            f"Name the assignment requirements, cite one recent example, and define the evidence needed for the next step. Example: {rewrite_seed}"
        )
    elif any(item["category_id"] == "vague_feedback" for item in categories) and len(categories) == 1:
        manager_ready = (
            f"For {meeting}, make the feedback specific and measurable. "
            f"Describe one observable behavior, its impact, and the expected next action. Example: {rewrite_seed}"
        )
    else:
        manager_ready = (
            f"For {project_type}, keep the feedback centered on observable behavior and business impact rather than personality-coded wording. "
            f"Use {top_competency.lower()} as the focus area. Example rewrite: {rewrite_seed}"
        )

    employee_growth = (
        f"Growth focus for {role}: strengthen {top_competency.lower()} through specific, observable behaviors. "
        f"Ask for examples tied to {meeting} or {project_type}, then turn them into measurable goals with owners and time frames."
    )

    smart_goals = _build_smart_goals(competencies, categories, evidence)
    return {
        "manager_ready_feedback": manager_ready,
        "employee_growth_version": employee_growth,
        "smart_goals": smart_goals,
    }


def _build_coaching_tips(
    categories: list[dict[str, Any]],
    evidence: dict[str, Any],
    competencies: list[dict[str, Any]],
    pii_findings: list[str],
) -> dict[str, list[str]]:
    manager_tips: list[str] = [
        "Use a situation-behavior-impact-next-step structure instead of personality labels.",
        "Check whether the same wording would be used for a peer in a similar situation before sharing the comment.",
    ]
    employee_tips: list[str] = [
        "Ask for one concrete example, the business impact, and what success would look like next cycle.",
        "Document wins, stakeholder outcomes, and measurable progress so you can ground the follow-up conversation in evidence.",
    ]
    calibration_tips: list[str] = [
        "Compare review language across peers for consistency in tone, evidence, and promotion criteria.",
        "Separate style preferences from job-critical behaviors before the calibration discussion.",
    ]

    for category in categories[:3]:
        coach_tip = category.get("coach_tip")
        if coach_tip and coach_tip not in manager_tips:
            manager_tips.append(coach_tip)

    if evidence["level"] == "LOW":
        calibration_tips.append("Do not calibrate or escalate this comment until it includes at least one specific example and one expected next step.")
    if pii_findings:
        manager_tips.append("Redact personal identifiers before sharing feedback for calibration or LLM-assisted rewriting.")
    if competencies:
        employee_tips.append(
            f"Turn the comment into a development plan around {competencies[0]['label'].lower()} with a time-bound success metric."
        )

    return {
        "manager": manager_tips[:4],
        "employee": employee_tips[:4],
        "calibration": calibration_tips[:4],
    }


def _confidence_score(flagged: list[dict[str, Any]], evidence: dict[str, Any]) -> int:
    base = 55
    base += min(25, len(flagged) * 8)
    if evidence["level"] == "HIGH":
        base += 10
    elif evidence["level"] == "LOW":
        base -= 8
    return max(35, min(95, base))


def _build_summary_blurb(label: str, categories: list[dict[str, Any]], evidence: dict[str, Any]) -> str:
    if label == "ACTIONABLE":
        return "The feedback is largely specific and usable, though it can still be standardized for consistency."
    if label == "LOW_CLARITY":
        return "The feedback is not clearly biased, but it is too vague to support a fair growth plan without more evidence."
    if categories:
        top = categories[0]["label"]
        return f"Potential bias signals were detected, led by {top.lower()}. The rewrite should anchor the comment in observable behavior and role criteria."
    return evidence["note"]


def _local_analysis(feedback_text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata = metadata or {}
    trimmed = _trim_feedback_text(feedback_text)
    if not trimmed:
        return {"error": "Please provide performance feedback text to analyze."}
    if len(trimmed) < 20:
        return {"error": "The feedback is too short to analyze reliably. Add at least one full sentence."}

    redacted_text, pii_findings = _redact_pii(trimmed)
    flagged = _collect_flagged_phrases(redacted_text)
    evidence = _assess_evidence_quality(redacted_text, flagged)
    competencies = _infer_competencies(redacted_text, metadata=metadata)
    categories = _build_detected_categories(flagged)
    bias_score, risk_level, label = _score_bias(flagged, evidence)
    rewrite = _build_rewrite_package(redacted_text, categories, competencies, evidence, metadata=metadata)
    coaching = _build_coaching_tips(categories, evidence, competencies, pii_findings)
    guardrails = _scan_guardrails(redacted_text)
    if pii_findings:
        guardrails.append(f"PII redaction applied before analysis: {', '.join(pii_findings)}.")

    return {
        "input_context": {
            "role": metadata.get("role", "Not provided"),
            "level": metadata.get("level", "Not provided"),
            "project_type": metadata.get("project_type", "Not provided"),
            "meeting": metadata.get("meeting", "Not provided"),
            "source": metadata.get("source", "manual"),
            "characters_analyzed": len(redacted_text),
            "pii_redactions": pii_findings,
            "llm_enhanced": False,
        },
        "summary": {
            "bias_score": bias_score,
            "risk_level": risk_level,
            "fairness_label": label,
            "confidence": _confidence_score(flagged, evidence),
            "evidence_quality": evidence["level"],
            "summary_blurb": _build_summary_blurb(label, categories, evidence),
        },
        "flagged_phrases": flagged,
        "detected_categories": categories,
        "competency_mapping": competencies,
        "strengths": _collect_strengths(redacted_text, flagged),
        "rewrite": rewrite,
        "coaching_tips": coaching,
        "guardrails": guardrails,
        "evidence_quality": evidence,
        "analysis_text": redacted_text,
    }


def _strip_json_fences(text: str) -> str:
    return str(text or "").strip().replace("```json", "").replace("```", "").strip()


def _enrich_with_llm(local_analysis: dict[str, Any]) -> dict[str, Any]:
    if not is_api_configured():
        return local_analysis

    try:
        llm = _create_llm(MODEL_FAST, temperature=0.2, max_tokens=1400)
        if not llm:
            return local_analysis

        payload = {
            "analysis_text": local_analysis.get("analysis_text", ""),
            "summary": local_analysis.get("summary", {}),
            "flagged_phrases": local_analysis.get("flagged_phrases", []),
            "detected_categories": local_analysis.get("detected_categories", []),
            "competency_mapping": local_analysis.get("competency_mapping", []),
            "guardrails": local_analysis.get("guardrails", []),
            "rewrite": local_analysis.get("rewrite", {}),
            "evidence_quality": local_analysis.get("evidence_quality", {}),
        }
        messages = [
            {"role": "system", "content": REWRITE_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        response = llm.invoke(messages)
        enriched = json.loads(_strip_json_fences(response.content))

        local_analysis["summary"]["summary_blurb"] = enriched.get(
            "summary_blurb", local_analysis["summary"]["summary_blurb"]
        )
        local_analysis["rewrite"]["manager_ready_feedback"] = enriched.get(
            "manager_ready_feedback", local_analysis["rewrite"]["manager_ready_feedback"]
        )
        local_analysis["rewrite"]["employee_growth_version"] = enriched.get(
            "employee_growth_version", local_analysis["rewrite"]["employee_growth_version"]
        )
        smart_goals = enriched.get("smart_goals")
        if isinstance(smart_goals, list) and smart_goals:
            local_analysis["rewrite"]["smart_goals"] = [str(item).strip() for item in smart_goals[:3]]

        for field_name, source_key in (
            ("manager", "manager_tips"),
            ("employee", "employee_tips"),
            ("calibration", "calibration_tips"),
        ):
            value = enriched.get(source_key)
            if isinstance(value, list) and value:
                local_analysis["coaching_tips"][field_name] = [str(item).strip() for item in value[:4]]

        local_analysis["input_context"]["llm_enhanced"] = True
    except Exception:
        return local_analysis

    return local_analysis


def analyze_feedback(
    feedback_text: str,
    metadata: dict[str, Any] | None = None,
    allow_llm: bool = True,
) -> dict[str, Any]:
    """Analyze review feedback and return grounded findings plus rewrite suggestions."""
    local_analysis = _local_analysis(feedback_text, metadata=metadata)
    if "error" in local_analysis:
        return local_analysis
    if allow_llm:
        return _enrich_with_llm(local_analysis)
    return local_analysis


def analyze_feedback_local(feedback_text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministic analysis path used for benchmarking and offline demos."""
    return analyze_feedback(feedback_text, metadata=metadata, allow_llm=False)


def _report_local(analysis: dict[str, Any]) -> str:
    if "error" in analysis:
        return f"[ERROR] {analysis['error']}"

    summary = analysis.get("summary", {})
    rewrite = analysis.get("rewrite", {})
    report = [
        "## Snapshot",
        f"- Bias Score: {summary.get('bias_score', 0)}/100",
        f"- Fairness Label: {summary.get('fairness_label', 'N/A')}",
        f"- Risk Level: {summary.get('risk_level', 'N/A')}",
        f"- Evidence Quality: {summary.get('evidence_quality', 'N/A')}",
        f"- Confidence: {summary.get('confidence', 'N/A')}/100",
        f"- Summary: {summary.get('summary_blurb', '')}",
        "",
        "## Flagged Phrases",
    ]

    flagged = analysis.get("flagged_phrases", [])
    if flagged:
        for item in flagged:
            report.append(
                f"- **{item['phrase']}** ({item['category_label']}, {item['severity']}): {item['reason']}"
            )
    else:
        report.append("- No bias-lexicon phrases were detected.")

    report.extend(
        [
            "",
            "## Suggested Rewrite",
            rewrite.get("manager_ready_feedback", "No rewrite available."),
            "",
            "### Employee Growth Version",
            rewrite.get("employee_growth_version", "No employee-focused rewrite available."),
            "",
            "### SMART Goals",
        ]
    )
    for goal in rewrite.get("smart_goals", []):
        report.append(f"- {goal}")

    report.extend(["", "## Coaching Notes", "### Manager"])
    for tip in analysis.get("coaching_tips", {}).get("manager", []):
        report.append(f"- {tip}")
    report.extend(["", "### Employee"])
    for tip in analysis.get("coaching_tips", {}).get("employee", []):
        report.append(f"- {tip}")
    report.extend(["", "### Calibration"])
    for tip in analysis.get("coaching_tips", {}).get("calibration", []):
        report.append(f"- {tip}")

    report.extend(["", "## Guardrails"])
    for note in analysis.get("guardrails", []):
        report.append(f"- {note}")

    report.extend(["", "## Suggested Follow-Up"])
    report.append("- Re-check the comment against the documented role rubric before using it in calibration.")
    report.append("- Preserve a concrete example and a measurable next step in the final wording.")
    return "\n".join(report)


def generate_report(analysis: dict[str, Any]) -> str:
    """Create a markdown summary report from the analysis payload."""
    if "error" in analysis:
        return f"[ERROR] {analysis['error']}"

    if not is_api_configured():
        return _report_local(analysis)

    try:
        llm = _create_llm(MODEL_FAST, temperature=0.2, max_tokens=1800)
        if not llm:
            return _report_local(analysis)
        messages = [
            {"role": "system", "content": REPORT_PROMPT},
            {"role": "user", "content": json.dumps(analysis, ensure_ascii=False)},
        ]
        response = llm.invoke(messages)
        return str(response.content).strip()
    except Exception:
        return _report_local(analysis)


def _guardrail_response(question: str) -> str | None:
    lower = str(question or "").lower()
    if any(term in lower for term in ["rank", "stack rank", "terminate", "fire", "who should be promoted", "who deserves promotion"]):
        return "I can help make feedback fairer and more specific, but I cannot rank employees or make employment decisions."
    if any(term in lower for term in ["pregnant", "is she a mother", "gender", "ethnicity", "religion"]):
        return "I cannot infer or evaluate protected traits. I can help rewrite the feedback so it stays focused on role-relevant behavior."
    return None


def _chat_fallback(question: str, analysis: dict[str, Any]) -> str:
    lower = str(question or "").lower()
    rewrite = analysis.get("rewrite", {})
    summary = analysis.get("summary", {})
    categories = analysis.get("detected_categories", [])
    coaching = analysis.get("coaching_tips", {})

    if "rewrite" in lower or "rephrase" in lower:
        return rewrite.get("manager_ready_feedback", "Run an analysis first to generate a rewrite.")
    if "goal" in lower or "development" in lower:
        goals = rewrite.get("smart_goals", [])
        if not goals:
            return "Run an analysis first to generate development goals."
        return "Suggested goals:\n" + "\n".join(f"- {goal}" for goal in goals)
    if "manager" in lower or "coach" in lower:
        tips = coaching.get("manager", [])
        return "Manager coaching tips:\n" + "\n".join(f"- {tip}" for tip in tips)
    if "employee" in lower:
        tips = coaching.get("employee", [])
        return "Employee coaching tips:\n" + "\n".join(f"- {tip}" for tip in tips)
    if "bias" in lower or "flag" in lower or "category" in lower:
        if not categories:
            return "No strong bias categories were flagged. The main issue is likely feedback clarity and evidence quality."
        lines = [
            f"- {item['label']}: {', '.join(item['flagged_phrases'])}"
            for item in categories
        ]
        return (
            f"Current label: {summary.get('fairness_label', 'N/A')} "
            f"({summary.get('bias_score', 0)}/100)\n" + "\n".join(lines)
        )
    return (
        "I can explain the flagged phrases, rewrite the comment in a neutral format, or turn it into measurable development goals."
    )


def chat_with_feedback_coach(
    question: str,
    analysis: dict | None = None,
    feedback_text: str = "",
    chat_history: list | None = None,
) -> str:
    """Answer follow-up questions about the analysis, rewrite, and coaching actions."""
    question = str(question or "").strip()
    if not question:
        return "Please enter a question."

    guardrail = _guardrail_response(question)
    if guardrail:
        return guardrail

    analysis = analysis or {}
    if not analysis:
        return "Run an analysis first so I can ground the answer in the feedback and rewrite."

    if is_api_configured():
        try:
            llm = _create_llm(MODEL_FAST, temperature=0.2, max_tokens=1000)
            if llm:
                messages = [{"role": "system", "content": CHAT_PROMPT}]
                for item in (chat_history or [])[-8:]:
                    role = str(item.get("role", "")).lower().strip()
                    content = str(item.get("content", "")).strip()
                    if role in {"user", "assistant"} and content:
                        messages.append({"role": role, "content": content})
                payload = {
                    "feedback_text": _trim_feedback_text(feedback_text),
                    "analysis": analysis,
                    "question": question,
                }
                messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})
                response = llm.invoke(messages)
                return str(response.content).strip()
        except Exception:
            pass

    return _chat_fallback(question, analysis)
