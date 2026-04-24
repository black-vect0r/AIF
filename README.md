# Reframe Review

Prototype Streamlit app for a hackathon problem statement:

> Bias Detection and Feedback Refinement Tool for Performance Reviews

This folder is self-contained. Run the app from inside `reframe_review_app/`.

The app ingests review feedback, flags potential bias patterns, identifies low-clarity comments, suggests standardized rewrites, generates coaching notes, and benchmarks itself on a synthetic dataset.

## What It Does

- Analyzes pasted or uploaded performance-review feedback
- Flags potential bias patterns such as:
  - tone policing
  - likability standards
  - double-bind / style penalties
  - vague personality-coded language
  - promotion gatekeeping
  - protected-attribute references
  - appearance-based feedback
  - low-clarity feedback
- Produces:
  - a bias score
  - fairness label
  - flagged phrases with explanations
  - manager-ready rewrite
  - employee growth version
  - measurable development goals
  - manager, employee, and calibration coaching tips
- Includes a synthetic dataset of 72 anonymized comments
- Includes a deterministic benchmark so the demo works offline
- Optionally uses an LLM for rewrite/report/chat enrichment when `GENAILAB_API_KEY` is configured

## Quick Start

```bash
cd reframe_review_app
python -m venv venv
venv\Scripts\activate
pip install -r backend/requirements.txt
streamlit run app.py
```

Optional `.env` for LLM-enhanced mode:

```bash
GENAILAB_API_KEY=sk-your-key
GENAILAB_BASE_URL=https://genailab.tcs.in
GENAILAB_MODEL_FAST=azure/genailab-maas-gpt-4o-mini
```

Without an API key, the app still runs in grounded local mode.

## App Structure

```text
app.py                           # Main Streamlit app
backend/
  feedback_engine.py             # Bias analysis, rewrites, coaching chat
  feedback_data.py               # Bias lexicon, competency taxonomy, synthetic dataset
  feedback_evaluator.py          # Deterministic benchmark on synthetic dataset
  doc_extractor.py               # PDF/TXT extraction helpers
  pdf_export.py                  # PDF export for analysis output
  requirements.txt
```

## Tabs

1. `Analyze Feedback`
   - paste text, upload PDF/TXT, or select a synthetic sample
   - inspect flagged phrases and category breakdown
   - generate rewrites, coaching notes, and exportable reports

2. `Feedback Coach`
   - ask follow-up questions about rewrites, goals, or calibration guidance

3. `Benchmark`
   - run the detector against the full synthetic dataset
   - inspect accuracy, precision/recall, and hardest cases

4. `Synthetic Dataset`
   - browse the generated dataset
   - inspect labels, categories, rewrites, and metadata

5. `Bias Guide`
   - review lexicon definitions, competency taxonomy, gold examples, and guardrails

## Analysis Approach

The app uses a layered pattern:

1. Redact obvious PII from the input
2. Detect grounded bias phrases from a local lexicon
3. Score evidence quality and infer likely competency areas
4. Build a structured rewrite and coaching package locally
5. Optionally refine rewrite/report/chat output with an LLM

This keeps the demo reliable even when the network or model is unavailable.

## Synthetic Data

The synthetic dataset includes:

- 24 `biased` examples
- 24 `low_clarity` examples
- 24 `actionable` examples

Metadata fields:

- `role`
- `level`
- `project_type`
- `meeting`
- `target_competency`
- `expected_categories`
- `gold_rewrite`

## Guardrails

- Treat outputs as coaching support, not legal findings
- Do not use the output as the sole input to promotion, compensation, or termination decisions
- Redact names, employee IDs, email addresses, and phone numbers
- Remove protected-trait references from final review text
- Require observable evidence before using comments in calibration

## Dependencies

See [backend/requirements.txt](backend/requirements.txt).
