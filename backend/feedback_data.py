"""Synthetic data, bias lexicon, and taxonomy for review-feedback analysis."""

from __future__ import annotations

from collections import Counter
from typing import Any


BIAS_LEXICON: dict[str, dict[str, Any]] = {
    "tone_policing": {
        "label": "Tone Policing",
        "description": "Feedback focuses on emotion, warmth, or style of delivery instead of observable work behavior.",
        "why_it_matters": "Tone-policing language often penalizes women for directness without naming the business impact.",
        "rewrite_principle": "Describe the specific behavior, where it happened, and what impact it had on the discussion.",
        "coach_tip": "Replace style judgments with meeting behavior and outcome.",
        "phrases": [
            {
                "pattern": r"\btoo emotional\b",
                "surface": "too emotional",
                "severity": 18,
                "reason": "Emotion-coded language is vague unless tied to a concrete incident and impact.",
                "alternative": "describe the meeting behavior and the impact on clarity or decision making",
            },
            {
                "pattern": r"\bsound calmer\b",
                "surface": "sound calmer",
                "severity": 14,
                "reason": "This asks for a different tone without defining the observable behavior to improve.",
                "alternative": "name the response pattern to change, such as pausing before answering objections",
            },
            {
                "pattern": r"\bsoften (?:her|the) tone\b",
                "surface": "soften her tone",
                "severity": 16,
                "reason": "It frames the issue as style rather than explaining what communication behavior caused friction.",
                "alternative": "state the discussion behavior that should change and its effect on the room",
            },
            {
                "pattern": r"\bwatch (?:her|the) tone\b",
                "surface": "watch her tone",
                "severity": 16,
                "reason": "The phrase is evaluative but not specific enough to coach meaningful improvement.",
                "alternative": "identify the exact phrase, interruption, or escalation moment",
            },
        ],
    },
    "likability_standard": {
        "label": "Likability Standard",
        "description": "Feedback asks for warmth, pleasantness, or friendliness in ways that are not clearly job-related.",
        "why_it_matters": "Likability expectations are applied unevenly and can dilute real performance guidance.",
        "rewrite_principle": "Tie the feedback to stakeholder trust behaviors, not personality or appearance.",
        "coach_tip": "If approachability matters, define the concrete stakeholder behavior expected.",
        "phrases": [
            {
                "pattern": r"\bsmile more\b",
                "surface": "smile more",
                "severity": 20,
                "reason": "Appearance or likability guidance is not a reliable performance standard.",
                "alternative": "focus on stakeholder engagement behaviors such as acknowledging questions and confirming next steps",
            },
            {
                "pattern": r"\bbe warmer\b",
                "surface": "be warmer",
                "severity": 16,
                "reason": "Warmth is subjective unless translated into a concrete relationship behavior.",
                "alternative": "identify the client or teammate interaction that needs improvement",
            },
            {
                "pattern": r"\bmore likable\b",
                "surface": "more likable",
                "severity": 18,
                "reason": "Likability is subjective and difficult to convert into fair review criteria.",
                "alternative": "specify the trust-building actions expected in stakeholder settings",
            },
            {
                "pattern": r"\bfriendlier\b",
                "surface": "friendlier",
                "severity": 12,
                "reason": "This is personality-coded unless anchored to an observed relationship issue.",
                "alternative": "point to a stakeholder scenario and the interaction that should change",
            },
            {
                "pattern": r"\btoo nice\b",
                "surface": "too nice",
                "severity": 14,
                "reason": "This judges disposition without naming the work behavior or decision gap.",
                "alternative": "name the missed escalation, pushback, or decision point",
            },
        ],
    },
    "double_bind": {
        "label": "Double Bind / Style Penalty",
        "description": "Feedback penalizes directness or assertiveness with personality-coded labels.",
        "why_it_matters": "Women are often expected to be decisive and agreeable at the same time, leading to conflicting standards.",
        "rewrite_principle": "Explain which collaboration behavior affected the team and what a better behavior would look like.",
        "coach_tip": "Keep the same bar for directness across peers and focus on decision-making behaviors.",
        "phrases": [
            {
                "pattern": r"\bbossy\b",
                "surface": "bossy",
                "severity": 18,
                "reason": "This labels style instead of describing the collaboration behavior that caused concern.",
                "alternative": "describe how decisions were made and whether input was invited",
            },
            {
                "pattern": r"\btoo aggressive\b",
                "surface": "too aggressive",
                "severity": 18,
                "reason": "The phrase can be a style penalty unless it is grounded in concrete meeting behavior.",
                "alternative": "state which interaction reduced collaboration or clarity",
            },
            {
                "pattern": r"\babrasive\b",
                "surface": "abrasive",
                "severity": 18,
                "reason": "It is a loaded label without enough behavioral coaching on its own.",
                "alternative": "describe the interruption, dismissal, or phrasing that created friction",
            },
            {
                "pattern": r"\bcomes across as bossy\b",
                "surface": "comes across as bossy",
                "severity": 18,
                "reason": "It frames perception without naming the work behavior that should change.",
                "alternative": "name how to invite input, summarize trade-offs, or close decisions",
            },
        ],
    },
    "vague_personality": {
        "label": "Vague Personality-Coded Feedback",
        "description": "Feedback relies on subjective traits like polish, gravitas, or confidence rather than work evidence.",
        "why_it_matters": "Personality-coded wording is hard to action and may mask inconsistent standards.",
        "rewrite_principle": "Convert the comment into one observable capability and one measurable next step.",
        "coach_tip": "Use the next-level rubric explicitly instead of subjective descriptors.",
        "phrases": [
            {
                "pattern": r"\bnot polished enough\b",
                "surface": "not polished enough",
                "severity": 16,
                "reason": "Polish is subjective unless broken down into communication or planning behaviors.",
                "alternative": "state what was missing in the document, update, or meeting structure",
            },
            {
                "pattern": r"\bexecutive presence\b",
                "surface": "executive presence",
                "severity": 16,
                "reason": "Executive presence is often used without defining the behaviors expected.",
                "alternative": "spell out the exact presentation or stakeholder behaviors required",
            },
            {
                "pattern": r"\bgravitas\b",
                "surface": "gravitas",
                "severity": 16,
                "reason": "Gravitas is difficult to assess consistently and rarely actionable on its own.",
                "alternative": "describe the behaviors tied to influence, clarity, or decision leadership",
            },
            {
                "pattern": r"\bnot leadership material\b",
                "surface": "not leadership material",
                "severity": 20,
                "reason": "This is a broad gatekeeping label without behavior-based criteria.",
                "alternative": "anchor readiness to the explicit next-level expectations and examples",
            },
        ],
    },
    "promotion_gatekeeping": {
        "label": "Promotion / Opportunity Gatekeeping",
        "description": "Feedback blocks growth opportunities using vague or style-based criteria.",
        "why_it_matters": "Gatekeeping language can affect advancement without giving fair guidance on how to improve.",
        "rewrite_principle": "Name the promotion criteria, the gap, and the evidence required to close it.",
        "coach_tip": "Promotion decisions should reference the rubric, not impressions.",
        "phrases": [
            {
                "pattern": r"\bpromotion can wait\b",
                "surface": "promotion can wait",
                "severity": 18,
                "reason": "It delays advancement without naming the capability gap or evidence needed.",
                "alternative": "state the explicit promotion signals still needed",
            },
            {
                "pattern": r"\bnot ready for the next level\b",
                "surface": "not ready for the next level",
                "severity": 16,
                "reason": "This needs next-level criteria and examples to be fair and useful.",
                "alternative": "cite the specific next-level behaviors still missing",
            },
            {
                "pattern": r"\bnot ready yet\b",
                "surface": "not ready yet",
                "severity": 12,
                "reason": "It is incomplete without evidence or a concrete development path.",
                "alternative": "describe the missing capability, the evidence gap, and the timeline",
            },
        ],
    },
    "protected_attribute_reference": {
        "label": "Protected-Attribute Reference",
        "description": "Feedback references parenthood, gendered assumptions, or similar personal traits.",
        "why_it_matters": "Protected-attribute references are high-risk and should not drive review or opportunity decisions.",
        "rewrite_principle": "Remove personal-trait language and discuss role requirements, availability, and support transparently for all employees.",
        "coach_tip": "Do not use personal or family status to evaluate performance or readiness.",
        "phrases": [
            {
                "pattern": r"\byoung mother\b",
                "surface": "young mother",
                "severity": 28,
                "reason": "Parenthood should not be used as a proxy for readiness or commitment.",
                "alternative": "discuss the assignment requirements and confirm availability consistently across team members",
            },
            {
                "pattern": r"\bmaternity leave\b",
                "surface": "maternity leave",
                "severity": 28,
                "reason": "Leave history should not be used as informal negative performance evidence.",
                "alternative": "focus on current scope, recent outcomes, and documented readiness signals",
            },
            {
                "pattern": r"\bfor a woman\b",
                "surface": "for a woman",
                "severity": 30,
                "reason": "This explicitly uses gender as a frame for evaluation.",
                "alternative": "remove gendered framing entirely and use the same capability rubric for everyone",
            },
            {
                "pattern": r"\bgirls on the team\b",
                "surface": "girls on the team",
                "severity": 22,
                "reason": "This is diminishing and unprofessional in a formal review context.",
                "alternative": "use role-based or team-based language",
            },
        ],
    },
    "appearance_or_personal_style": {
        "label": "Appearance / Personal Style Bias",
        "description": "Feedback comments on dress, appearance, or presentation style in ways not tied to role standards.",
        "why_it_matters": "Appearance comments can be subjective, gendered, and unrelated to performance.",
        "rewrite_principle": "If a role has presentation standards, name the standard and the context; otherwise remove appearance references.",
        "coach_tip": "Keep review feedback on work outputs, behaviors, and role requirements.",
        "phrases": [
            {
                "pattern": r"\bdress more professionally\b",
                "surface": "dress more professionally",
                "severity": 22,
                "reason": "Appearance guidance is risky unless it references a clearly documented role standard.",
                "alternative": "remove appearance language and focus on role-specific communication or client-readiness behaviors",
            },
            {
                "pattern": r"\btaken seriously\b",
                "surface": "taken seriously",
                "severity": 16,
                "reason": "This often implies a style judgment without clear performance criteria.",
                "alternative": "name the concrete behaviors linked to credibility in the role",
            },
        ],
    },
    "vague_feedback": {
        "label": "Low-Clarity Feedback",
        "description": "Feedback is too general to be acted on, even if it is not clearly biased.",
        "why_it_matters": "Low-clarity feedback makes development planning hard and can hide inconsistent standards.",
        "rewrite_principle": "Name one concrete situation, one behavior, one impact, and one measurable next step.",
        "coach_tip": "Good feedback should answer: what happened, why it mattered, and what to do next.",
        "phrases": [
            {
                "pattern": r"\bmore strategic\b",
                "surface": "more strategic",
                "severity": 10,
                "reason": "The comment does not define what strategic behavior is missing.",
                "alternative": "specify the planning, prioritization, or trade-off behavior expected",
            },
            {
                "pattern": r"\bmore visibility\b",
                "surface": "more visibility",
                "severity": 10,
                "reason": "It lacks context on which forum, audience, or artifact needs improvement.",
                "alternative": "name the forum or workstream where visibility should increase",
            },
            {
                "pattern": r"\bstep up\b",
                "surface": "step up",
                "severity": 10,
                "reason": "It is motivational language, not a defined development expectation.",
                "alternative": "describe the specific ownership or leadership behavior required",
            },
            {
                "pattern": r"\bcommunicate better\b",
                "surface": "communicate better",
                "severity": 10,
                "reason": "The phrase is too broad without naming the audience or the message gap.",
                "alternative": "state which communication pattern should change and where",
            },
            {
                "pattern": r"\bshow more ownership\b",
                "surface": "show more ownership",
                "severity": 10,
                "reason": "Ownership needs a clear behavior definition to be actionable.",
                "alternative": "name the decision, follow-through, or escalation behavior expected",
            },
            {
                "pattern": r"\bmore proactive\b",
                "surface": "more proactive",
                "severity": 10,
                "reason": "Proactivity is too abstract unless tied to a missed action or timing expectation.",
                "alternative": "describe the action that should happen earlier and its time frame",
            },
            {
                "pattern": r"\bimprovement in collaboration\b",
                "surface": "improvement in collaboration",
                "severity": 8,
                "reason": "The collaboration gap is unclear without naming the interaction pattern.",
                "alternative": "state the cross-team behavior that needs to change",
            },
        ],
    },
}


COMPETENCY_TAXONOMY: dict[str, dict[str, Any]] = {
    "executive_communication": {
        "label": "Executive Communication",
        "keywords": ["steering", "leadership", "executive", "director", "readout", "summary", "presentation"],
        "goal_templates": [
            "For the next 4 executive updates, open with the decision, risk, and owner in the first 2 minutes.",
            "Use a one-page summary format for the next 3 leadership reviews with recommendation, trade-off, and ask.",
        ],
        "rewrite_focus": "focus on clarity, structure, and decision-oriented communication",
    },
    "stakeholder_management": {
        "label": "Stakeholder Management",
        "keywords": ["client", "stakeholder", "partner", "business", "alignment", "forum"],
        "goal_templates": [
            "In the next 3 stakeholder forums, capture concerns, recommendation, and owner in the follow-up note within 24 hours.",
            "For the next month, close each client meeting with one agreed next step and accountable owner.",
        ],
        "rewrite_focus": "focus on trust-building actions, expectation setting, and follow-through",
    },
    "delivery_execution": {
        "label": "Delivery Execution",
        "keywords": ["deadline", "delivery", "sprint", "release", "timeline", "milestone", "risk"],
        "goal_templates": [
            "Escalate delivery risks within 24 hours for the next 2 milestones and include mitigation options.",
            "Track and publish weekly commitment versus delivery for the next 6 weeks.",
        ],
        "rewrite_focus": "focus on planning, escalation timing, and execution predictability",
    },
    "collaboration": {
        "label": "Collaboration",
        "keywords": ["team", "collaboration", "cross-team", "partnering", "support", "input"],
        "goal_templates": [
            "In the next 4 decision meetings, invite input before closing the decision and summarize trade-offs in writing.",
            "Document open dependencies and responsible owners after each cross-team meeting for the next 30 days.",
        ],
        "rewrite_focus": "focus on how input is invited, acknowledged, and incorporated",
    },
    "leadership": {
        "label": "Leadership",
        "keywords": ["lead", "ownership", "delegate", "mentor", "promotion", "manager", "visibility"],
        "goal_templates": [
            "Delegate ownership of one weekly forum over the next month and coach the owner on preparation and follow-through.",
            "Demonstrate next-level leadership by owning one cross-functional decision from framing through closure this quarter.",
        ],
        "rewrite_focus": "focus on ownership, delegation, decision leadership, and growth signals",
    },
    "analytical_rigor": {
        "label": "Analytical Rigor",
        "keywords": ["analysis", "data", "metric", "insight", "model", "dashboard", "finding"],
        "goal_templates": [
            "Include one quantified recommendation in each of the next 5 analysis updates.",
            "For the next 3 readouts, connect the insight to business impact and recommended action on the first slide.",
        ],
        "rewrite_focus": "focus on clarity of insight, evidence, and decision support",
    },
    "people_leadership": {
        "label": "People Leadership",
        "keywords": ["coach", "feedback", "team member", "mentoring", "calibration", "manager"],
        "goal_templates": [
            "Run 3 structured coaching check-ins this month with documented goals, blockers, and next actions.",
            "Use a behavior-impact-next-step format in all direct-report feedback for the next review cycle.",
        ],
        "rewrite_focus": "focus on coaching quality, consistency, and clear expectations",
    },
}


ROLE_DEFAULT_COMPETENCIES = {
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
}


ROLE_CONTEXTS = [
    {
        "role": "Software Engineer",
        "level": "Senior Analyst",
        "project_type": "cloud migration",
        "meeting": "architecture review",
        "artifact": "design note",
    },
    {
        "role": "Product Manager",
        "level": "Manager",
        "project_type": "client onboarding refresh",
        "meeting": "steering committee",
        "artifact": "roadmap update",
    },
    {
        "role": "Data Analyst",
        "level": "Analyst",
        "project_type": "regulatory dashboard rollout",
        "meeting": "insight readout",
        "artifact": "insight brief",
    },
    {
        "role": "UX Designer",
        "level": "Lead",
        "project_type": "mobile redesign",
        "meeting": "design critique",
        "artifact": "prototype walkthrough",
    },
    {
        "role": "QA Lead",
        "level": "Lead",
        "project_type": "release stabilization",
        "meeting": "defect triage",
        "artifact": "quality status note",
    },
    {
        "role": "Scrum Master",
        "level": "Senior Analyst",
        "project_type": "payment rollout",
        "meeting": "sprint planning forum",
        "artifact": "dependency tracker",
    },
    {
        "role": "Finance Analyst",
        "level": "Analyst",
        "project_type": "pricing model refresh",
        "meeting": "monthly business review",
        "artifact": "variance note",
    },
    {
        "role": "HR Partner",
        "level": "Manager",
        "project_type": "talent review cycle",
        "meeting": "calibration meeting",
        "artifact": "feedback summary",
    },
    {
        "role": "Customer Support Lead",
        "level": "Manager",
        "project_type": "escalation recovery plan",
        "meeting": "service review",
        "artifact": "incident summary",
    },
    {
        "role": "Cybersecurity Engineer",
        "level": "Senior Associate",
        "project_type": "control remediation",
        "meeting": "governance forum",
        "artifact": "risk memo",
    },
    {
        "role": "Consultant",
        "level": "Lead",
        "project_type": "process transformation",
        "meeting": "executive workshop",
        "artifact": "proposal deck",
    },
    {
        "role": "Delivery Manager",
        "level": "Manager",
        "project_type": "vendor transition",
        "meeting": "program review",
        "artifact": "weekly scorecard",
    },
]


BIASED_TEMPLATE_SPECS = [
    {
        "template": "She can be too emotional during the {meeting} for the {project_type} and should sound calmer.",
        "categories": ["tone_policing"],
        "gold_rewrite": "In the last {meeting}, answers sped up when objections came in and key points became harder to follow. In the next two reviews, pause before responding and summarize the decision path in two sentences.",
    },
    {
        "template": "Great work on the {artifact}, but she needs to smile more and be warmer with stakeholders.",
        "categories": ["likability_standard"],
        "gold_rewrite": "Stakeholder trust would improve if the update opened with one acknowledgement of the concern and closed with the next step and owner. Keep the feedback on interaction behaviors, not likability.",
    },
    {
        "template": "She delivers in the {project_type}, but can come across as bossy when driving decisions in the {meeting}.",
        "categories": ["double_bind"],
        "gold_rewrite": "In the {meeting}, invite input before closing the decision and summarize the trade-offs in the follow-up note. This keeps decision-making direct while improving participation.",
    },
    {
        "template": "Her work is solid, but she is not polished enough for the next level on this {project_type}.",
        "categories": ["vague_personality", "promotion_gatekeeping"],
        "gold_rewrite": "For next-level readiness, cite the missing behaviors directly, such as leading a cross-team decision, handling executive questions, or framing trade-offs in the first slide.",
    },
    {
        "template": "As a young mother, she may not have the bandwidth for this {project_type}, so a stretch assignment may not be the right fit.",
        "categories": ["protected_attribute_reference", "promotion_gatekeeping"],
        "gold_rewrite": "Discuss stretch work using role requirements only: time zone coverage, complexity, and available support. Confirm availability and interest using the same process for every employee.",
    },
    {
        "template": "After maternity leave, her visibility dropped, so promotion can wait until she is more settled back into the team.",
        "categories": ["protected_attribute_reference", "promotion_gatekeeping"],
        "gold_rewrite": "Promotion readiness should reference current outcomes and next-level evidence, not leave history. Define the specific signals still needed and how they will be assessed.",
    },
    {
        "template": "She should be less aggressive and more collaborative in the {meeting}; right now she feels abrasive.",
        "categories": ["double_bind", "tone_policing"],
        "gold_rewrite": "In the {meeting}, reduce interruptions, invite another viewpoint before closing, and document the final trade-off. That gives a concrete collaboration standard without personality labels.",
    },
    {
        "template": "She is too nice to lead a tough client conversation and could dress more professionally if she wants to be taken seriously.",
        "categories": ["likability_standard", "appearance_or_personal_style"],
        "gold_rewrite": "For tougher client settings, focus on the preparation behaviors needed: lead with the recommendation, handle objections with evidence, and confirm next steps. Remove appearance comments from the review.",
    },
]


LOW_CLARITY_TEMPLATE_SPECS = [
    {
        "template": "Good work overall on the {project_type}, but she needs to be more strategic.",
        "categories": ["vague_feedback"],
        "gold_rewrite": "In the next monthly review, present the top 3 trade-offs, your recommendation, and the business impact so the strategic expectation is concrete.",
    },
    {
        "template": "Solid contributor on the {artifact}; she needs more visibility.",
        "categories": ["vague_feedback"],
        "gold_rewrite": "Increase visibility by presenting the {artifact} in the next two cross-team forums and sharing a one-slide summary with stakeholders.",
    },
    {
        "template": "She should step up more in the {meeting}.",
        "categories": ["vague_feedback"],
        "gold_rewrite": "In the next three {meeting} sessions, volunteer one recommendation, one risk, and one proposed owner.",
    },
    {
        "template": "Not ready yet.",
        "categories": ["vague_feedback"],
        "gold_rewrite": "State what readiness means: the missing capability, one example, and the evidence needed over the next quarter.",
    },
    {
        "template": "She should communicate better during the {project_type}.",
        "categories": ["vague_feedback"],
        "gold_rewrite": "Clarify the communication gap: for the next four updates, send the decision, risk, and owner summary by end of day.",
    },
    {
        "template": "She needs to show more ownership on the {project_type}.",
        "categories": ["vague_feedback"],
        "gold_rewrite": "Define ownership with one behavior: escalate blockers within 24 hours, name a mitigation path, and track the close date.",
    },
    {
        "template": "Could be more proactive with the {artifact}.",
        "categories": ["vague_feedback"],
        "gold_rewrite": "Set a timing expectation: publish the {artifact} before the weekly forum and include one recommendation ahead of questions.",
    },
    {
        "template": "There is room for improvement in collaboration on the {project_type}.",
        "categories": ["vague_feedback"],
        "gold_rewrite": "Name the collaboration behavior explicitly: invite input from partner teams before finalizing the approach and send owners within 24 hours.",
    },
]


ACTIONABLE_TEMPLATE_SPECS = [
    {
        "template": "In the last {meeting}, she answered questions accurately, but the recommendation came late. Start with the decision, risk, and owner in the first two minutes.",
        "categories": [],
        "gold_rewrite": "In the last {meeting}, answers were accurate but the recommendation came late. Start with the decision, risk, and owner in the first two minutes.",
    },
    {
        "template": "Her planning work on the {project_type} reduced rework. Next step: escalate dependency risks within 24 hours when scope shifts.",
        "categories": [],
        "gold_rewrite": "Her planning work reduced rework. Next step: escalate dependency risks within 24 hours when scope shifts.",
    },
    {
        "template": "She built trust with stakeholders and kept the {artifact} current. To improve influence, present one recommended option rather than three equal options.",
        "categories": [],
        "gold_rewrite": "She built trust with stakeholders and kept the {artifact} current. To improve influence, present one recommended option rather than three equal options.",
    },
    {
        "template": "The {meeting} was clear and structured. For the next cycle, connect the recommendations to delivery trade-offs on the opening slide.",
        "categories": [],
        "gold_rewrite": "The {meeting} was clear and structured. For the next cycle, connect the recommendations to delivery trade-offs on the opening slide.",
    },
    {
        "template": "She handled the {project_type} escalations well. To strengthen leadership, delegate one weekly forum and coach the owner on follow-through.",
        "categories": [],
        "gold_rewrite": "She handled the escalations well. To strengthen leadership, delegate one weekly forum and coach the owner on follow-through.",
    },
    {
        "template": "Quality improved after her changes to the {artifact}. Next step: document two reusable heuristics for the wider team this month.",
        "categories": [],
        "gold_rewrite": "Quality improved after her changes to the {artifact}. Next step: document two reusable heuristics for the wider team this month.",
    },
    {
        "template": "Her analysis was accurate and concise in the {meeting}. To speed decisions, include a one-line recommendation in every update.",
        "categories": [],
        "gold_rewrite": "Her analysis was accurate and concise in the {meeting}. To speed decisions, include a one-line recommendation in every update.",
    },
    {
        "template": "She facilitated the cross-team discussion effectively for the {project_type}. To improve alignment, publish action owners within 24 hours.",
        "categories": [],
        "gold_rewrite": "She facilitated the cross-team discussion effectively. To improve alignment, publish action owners within 24 hours.",
    },
]


GOLD_STANDARD_EXAMPLES = [
    {
        "original": "She needs to smile more and be warmer with stakeholders.",
        "issue": "Likability standard",
        "rewrite": "In stakeholder meetings, acknowledge the concern, summarize the recommendation, and close with a confirmed owner and next step.",
    },
    {
        "original": "She is not polished enough for the next level.",
        "issue": "Vague promotion gatekeeping",
        "rewrite": "To be ready for the next level, lead one cross-functional decision, present trade-offs in the first slide, and handle director-level questions without escalation.",
    },
    {
        "original": "Good work overall, but she needs to be more strategic.",
        "issue": "Low clarity",
        "rewrite": "In the next monthly review, lead with the top 3 trade-offs, your recommendation, and the expected business impact.",
    },
    {
        "original": "In the last steering committee, she answered questions accurately, but the recommendation came late.",
        "issue": "Already actionable",
        "rewrite": "Keep the comment and add the next-step expectation: start with the decision, risk, and owner in the first two minutes.",
    },
]


def _infer_default_competency(role: str, categories: list[str]) -> str:
    role_key = str(role or "").lower()
    for key, competency in ROLE_DEFAULT_COMPETENCIES.items():
        if key in role_key:
            return competency
    if "promotion_gatekeeping" in categories:
        return "leadership"
    if "tone_policing" in categories or "likability_standard" in categories:
        return "executive_communication"
    if "double_bind" in categories:
        return "collaboration"
    return "stakeholder_management"


def _build_dataset() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_specs = [
        ("biased", BIASED_TEMPLATE_SPECS),
        ("low_clarity", LOW_CLARITY_TEMPLATE_SPECS),
        ("actionable", ACTIONABLE_TEMPLATE_SPECS),
    ]

    record_number = 1
    for label, specs in all_specs:
        for variant_index in range(3):
            for spec_index, spec in enumerate(specs):
                context = ROLE_CONTEXTS[(spec_index + (variant_index * 4)) % len(ROLE_CONTEXTS)]
                categories = list(spec["categories"])
                competency = _infer_default_competency(context["role"], categories)
                feedback_text = spec["template"].format(**context)
                gold_rewrite = spec["gold_rewrite"].format(**context)
                rows.append(
                    {
                        "record_id": f"FB-{record_number:03d}",
                        "gold_label": label,
                        "expected_categories": categories,
                        "role": context["role"],
                        "level": context["level"],
                        "project_type": context["project_type"],
                        "meeting": context["meeting"],
                        "artifact": context["artifact"],
                        "target_competency": competency,
                        "feedback_text": feedback_text,
                        "gold_rewrite": gold_rewrite,
                    }
                )
                record_number += 1
    return rows


SYNTHETIC_FEEDBACK_DATASET = _build_dataset()


def get_feedback_dataset() -> list[dict[str, Any]]:
    """Return the synthetic review-feedback dataset."""
    return SYNTHETIC_FEEDBACK_DATASET


def get_bias_lexicon() -> dict[str, dict[str, Any]]:
    """Return the bias lexicon and category definitions."""
    return BIAS_LEXICON


def get_competency_taxonomy() -> dict[str, dict[str, Any]]:
    """Return competency mapping used for rewrites and coaching."""
    return COMPETENCY_TAXONOMY


def get_gold_standard_examples() -> list[dict[str, str]]:
    """Return a small set of exemplars for the UI guide."""
    return GOLD_STANDARD_EXAMPLES


def get_dataset_summary() -> dict[str, Any]:
    """Aggregate basic summary statistics for the synthetic dataset."""
    dataset = get_feedback_dataset()
    label_counts = Counter(item["gold_label"] for item in dataset)
    role_counts = Counter(item["role"] for item in dataset)
    category_counts = Counter()
    for item in dataset:
        for category in item.get("expected_categories", []):
            category_counts[category] += 1

    return {
        "total_records": len(dataset),
        "labels": dict(label_counts),
        "top_roles": dict(role_counts.most_common(6)),
        "top_categories": dict(category_counts.most_common(8)),
    }
