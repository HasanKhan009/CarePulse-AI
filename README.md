# CarePulse AI — Smart Hospital Patient Portal

CarePulse AI is a prototype smart hospital patient portal built for the **Principles of AI** final project. It integrates four core workflows with machine learning, structured clinical explanations, input validation, and human-in-the-loop safety guardrails:

1. **Smart Appointment Booking:** Supervised machine learning model (`RandomForestClassifier` trained on synthetic triage data, evaluated against a `LogisticRegression` baseline) recommending medical specialty and appointment slot, plus emergency red-flag alerts.
2. **Insurance Verification & Co-Pay Estimator:** Validates policy IDs and estimates deductible impact, co-pay amounts, insurer share, and approval likelihood.
3. **Lab Report Plain-Language Translator & Flag Detector:** Parses lab lines or uploaded `.txt`/`.csv`/`.pdf` files, flags values outside standard reference ranges, and provides plain-language explanations (with optional OpenAI API support and offline fallback).
4. **Conditional Sick Leave Certificate Generator:** Drafts a structured, verifiable sick leave summary aligned with visit type, severity, and rest-day caps, with `.txt` download and mandatory physician authorization notice.

## Setup & Reproduction Instructions

1. Install Python 3.10+ and open the project folder `CarePulse-AI`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train and evaluate the triage model (generates `synthetic_hospital_data.csv`, `model_evaluation.png`, and `triage_model.joblib`):
   ```bash
   python train_model.py
   ```
4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

*(Note: If `triage_model.joblib` is not present when `app.py` starts, the app will automatically train a fallback `RandomForestClassifier` on the synthetic dataset.)*

## Optional LLM Configuration

The app runs locally out of the box with deterministic rules and plain-language summaries. To enable LLM-generated lab explanations in **Module C**, enter an OpenAI API key in the sidebar (`gpt-4o-mini` is used when a key is provided).

## Safety & Limitations

* **Not Medical Advice:** Built on synthetic data for educational and decision-support demonstration purposes only; it does not diagnose conditions, prescribe treatment, or replace licensed clinicians.
* **Emergency Escalation:** Red-flag text keywords and high-severity/chest-symptom inputs trigger urgent emergency guidance rather than routine clinic scheduling.
* **Draft Certificates:** Sick leave outputs are marked as drafts requiring licensed physician review and official hospital issuance.