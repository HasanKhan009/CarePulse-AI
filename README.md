# CarePulse AI — Smart Hospital Patient Portal

CarePulse AI is a prototype smart hospital patient portal built for the **Principles of AI** final project. It integrates four core workflows with machine learning, structured clinical explanations, input validation, and human-in-the-loop safety guardrails:

1. **Smart Appointment Booking:** Supervised machine learning model (`RandomForestClassifier` trained on synthetic triage data, evaluated against a `LogisticRegression` baseline) recommending medical specialty and appointment slot, plus emergency red-flag alerts.
2. **Insurance Verification & Co-Pay Estimator:** Validates policy IDs and estimates deductible impact, co-pay amounts, insurer share, and approval likelihood.
3. **Lab Report Plain-Language Translator & Flag Detector:** Parses lab lines or uploaded `.txt`/`.csv`/`.pdf` files, flags values outside standard reference ranges, and provides plain-language explanations (with optional OpenAI API support and offline fallback).
4. **Conditional Sick Leave Certificate Generator:** Drafts a structured, verifiable sick leave summary aligned with visit type, severity, and rest-day caps, with `.txt` download and mandatory physician authorization notice.

## Setup & Reproduction Instructions

1. Install Python 3.10+ and create/open the project folder `CarePulse-AI`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt