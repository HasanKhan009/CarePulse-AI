import io
import os
import re
import uuid
from datetime import date, timedelta
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from train_model import generate_synthetic_dataset

st.set_page_config(
    page_title="CarePulse AI — Smart Hospital Portal",
    page_icon="🏥",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(90deg, #0F766E 0%, #115E59 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 12px;
            color: white;
            margin-bottom: 1.2rem;
        }
        .disclaimer-box {
            background-color: #FFFBEB;
            border-left: 5px solid #D97706;
            padding: 0.9rem 1.1rem;
            border-radius: 6px;
            color: #78350F;
            margin: 0.75rem 0;
        }
        .emergency-box {
            background-color: #FEF2F2;
            border-left: 5px solid #DC2626;
            padding: 0.9rem 1.1rem;
            border-radius: 6px;
            color: #7F1D1D;
            margin: 0.75rem 0;
        }
        .result-card {
            background-color: #F0FDFA;
            border: 1px solid #99F6E4;
            padding: 1rem 1.2rem;
            border-radius: 10px;
            margin-top: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_COLS = [
    "age",
    "severity",
    "duration_days",
    "chest_or_palp",
    "joint_or_back",
    "cough_or_breath",
    "fever_or_fatigue",
    "chronic_condition",
]

EMERGENCY_KEYWORDS = [
    "chest pain",
    "crushing chest",
    "can't breathe",
    "cannot breathe",
    "shortness of breath at rest",
    "stroke",
    "fainting",
    "unconscious",
    "severe bleeding",
    "suicidal",
]

LAB_REFERENCE_RANGES = {
    "hemoglobin": {"unit": "g/dL", "low": 12.0, "high": 17.5, "plain": "Carries oxygen from your lungs to the rest of your body."},
    "wbc": {"unit": "10^3/uL", "low": 4.0, "high": 11.0, "plain": "White blood cells that help fight infections and inflammation."},
    "glucose": {"unit": "mg/dL", "low": 70.0, "high": 99.0, "plain": "Blood sugar level (fasting reference range shown)."},
    "hba1c": {"unit": "%", "low": 4.0, "high": 5.6, "plain": "Average blood sugar control over roughly the past 2 to 3 months."},
    "creatinine": {"unit": "mg/dL", "low": 0.6, "high": 1.3, "plain": "Waste product filtered by the kidneys; reflects kidney filtration."},
    "ldl": {"unit": "mg/dL", "low": 0.0, "high": 100.0, "plain": "Low-density lipoprotein cholesterol; high levels can add plaque risk over time."},
    "tsh": {"unit": "mIU/L", "low": 0.4, "high": 4.0, "plain": "Thyroid-stimulating hormone that regulates metabolism."},
}

SAMPLE_LAB_REPORT = (
    "Hemoglobin: 10.6 g/dL\n"
    "WBC: 12.4 10^3/uL\n"
    "Glucose: 118 mg/dL\n"
    "LDL: 142 mg/dL"
)


@st.cache_resource
def load_or_train_triage_model():
    """Load saved triage model or train a fallback model cleanly if missing."""
    if os.path.exists("triage_model.joblib"):
        bundle = joblib.load("triage_model.joblib")
        return bundle["model"], bundle.get("tuned_metrics", {})

    df = generate_synthetic_dataset()
    X = df[FEATURE_COLS]
    y = df["recommended_specialty"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    acc = float((model.predict(X_test) == y_test).mean())
    return model, {"accuracy": acc}


def detect_emergency_text(text: str) -> bool:
    lowered = (text or "").lower()
    return any(kw in lowered for kw in EMERGENCY_KEYWORDS)


def parse_lab_lines(raw_text: str):
    """Parse lines like 'Hemoglobin: 10.5 g/dL' or 'Glucose = 145 mg/dL'."""
    findings = []
    for line in (raw_text or "").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        match = re.search(
            r"([A-Za-z0-9_ ()/-]+?)\s*[:=]\s*([-+]?\d*\.?\d+)\s*([A-Za-z0-9^/%.-]*)",
            cleaned,
        )
        if not match:
            continue
        marker_raw = match.group(1).strip()
        val = float(match.group(2))
        unit = match.group(3).strip()
        key = marker_raw.lower()

        matched_ref = None
        for ref_key, ref_info in LAB_REFERENCE_RANGES.items():
            if ref_key in key:
                matched_ref = (ref_key, ref_info)
                break

        if matched_ref:
            _, info = matched_ref
            if val < info["low"]:
                status = "LOW (Flagged)"
            elif val > info["high"]:
                status = "HIGH (Flagged)"
            else:
                status = "Normal"
            ref_str = f"{info['low']} - {info['high']} {info['unit']}"
            plain_desc = info["plain"]
        else:
            status = "Unmapped Reference (Review with Clinician)"
            ref_str = "Provider Reference Needed"
            plain_desc = "Biomarker not in built-in demo table; confirm range on your official lab sheet."

        findings.append(
            {
                "Biomarker": marker_raw,
                "Value": val,
                "Unit": unit if unit else (matched_ref[1]["unit"] if matched_ref else "-"),
                "Reference Range": ref_str,
                "Status": status,
                "Plain-Language Meaning": plain_desc,
            }
        )
    return findings


def generate_llm_explanation(prompt_text: str, api_key: str):
    """Optional OpenAI API call when a user supplies an API key."""
    if not api_key or not api_key.strip():
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key.strip())
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful clinical communication assistant. Explain health information in "
                        "clear, calm plain language without diagnosing. Include 2-3 helpful questions for the "
                        "doctor and remind the patient to confirm with a licensed physician."
                    ),
                },
                {"role": "user", "content": prompt_text},
            ],
        )
        return resp.choices[0].message.content
    except Exception as exc:
        return f"[API Notice: Could not reach external LLM ({exc}). Using built-in safe summary instead.]"


def extract_uploaded_text(uploaded_file) -> str:
    """Safely read text from uploaded .txt, .csv, or .pdf files."""
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    if len(raw_bytes) == 0:
        raise ValueError("Uploaded file is empty.")
    if name.endswith(".txt") or name.endswith(".csv"):
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("File encoding is not valid UTF-8 text.") from exc
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            pages_text = [page.extract_text() or "" for page in reader.pages]
            combined = "\n".join(pages_text).strip()
            if not combined:
                raise ValueError("PDF contained no readable text layer.")
            return combined
        except Exception as exc:
            raise ValueError(f"Unable to parse PDF file cleanly: {exc}") from exc
    raise ValueError("Unsupported file type. Please upload a .txt, .csv, or .pdf file.")


if "lab_report_text" not in st.session_state:
    st.session_state["lab_report_text"] = ""
if "last_uploaded_file_name" not in st.session_state:
    st.session_state["last_uploaded_file_name"] = None

st.markdown(
    """
    <div class="main-header">
        <h1 style="margin:0;">CarePulse AI — Smart Hospital Patient Portal</h1>
        <p style="margin:0.35rem 0 0 0; opacity:0.92;">
            Intelligent Care, Instant Clarity | Symptom Triage • Insurance Estimator • Lab Translator • Sick Leave Drafts
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Human-in-the-Loop Safety Disclaimer:</strong> CarePulse AI is an educational & decision-support
        prototype using synthetic data. It does <strong>not</strong> provide a medical diagnosis, prescribe treatment,
        or issue legally binding medical certificates without licensed physician review. If you have severe chest pain,
        trouble breathing, or any medical emergency, call emergency services immediately.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Patient Session & Settings")
    patient_name = st.text_input("Patient Full Name", value="Jordan Taylor")
    patient_age = st.number_input("Patient Age (Years)", min_value=1, max_value=110, value=34)
    chronic_flag = st.checkbox("Has Chronic Condition (e.g., Hypertension, Diabetes, Asthma)", value=False)
    st.divider()
    st.subheader("Optional LLM API Key")
    openai_key = st.text_input(
        "OpenAI API Key (Optional)",
        type="password",
        help="Leave blank to run 100% locally with built-in deterministic clinical explanations.",
    )

model, _ = load_or_train_triage_model()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Smart Appointment Booking",
        "2. Insurance & Co-Pay Check",
        "3. Lab Report Analyzer",
        "4. Sick Leave Generator",
    ]
)

with tab1:
    st.subheader("Module A: Symptom-to-Specialty Booking Engine")
    st.write("Describe your symptoms and severity to receive a specialty recommendation and appointment slot.")

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        free_text_symptoms = st.text_area(
            "Describe Symptoms in Your Own Words",
            placeholder="Example: Mild shortness of breath and dry cough for 4 days...",
            height=95,
        )
        severity = st.slider("Symptom Severity (1 = Mild, 10 = Severe)", min_value=1, max_value=10, value=5)
        duration_days = st.number_input("Symptom Duration (Days)", min_value=1, max_value=90, value=3)

        c1, c2 = st.columns(2)
        with c1:
            chest_or_palp = st.checkbox("Chest discomfort or palpitations")
            joint_or_back = st.checkbox("Joint, muscle, or back pain")
        with c2:
            cough_or_breath = st.checkbox("Cough or shortness of breath")
            fever_or_fatigue = st.checkbox("Fever or unusual fatigue")

        preferred_date = st.date_input(
            "Preferred Appointment Date",
            min_value=date.today(),
            value=date.today() + timedelta(days=1),
        )
        book_clicked = st.button("Analyze Symptoms & Recommend Slot", type="primary")

    with col_right:
        if book_clicked:
            emergency_hit = detect_emergency_text(free_text_symptoms) or (
                severity >= 9 or (chest_or_palp and severity >= 7)
            )

            X_input = pd.DataFrame(
                [
                    {
                        "age": int(patient_age),
                        "severity": int(severity),
                        "duration_days": int(duration_days),
                        "chest_or_palp": int(chest_or_palp),
                        "joint_or_back": int(joint_or_back),
                        "cough_or_breath": int(cough_or_breath),
                        "fever_or_fatigue": int(fever_or_fatigue),
                        "chronic_condition": int(chronic_flag),
                    }
                ],
                columns=FEATURE_COLS,
            )

            pred_specialty = model.predict(X_input)[0]
            probs = model.predict_proba(X_input)[0]
            confidence = float(np.max(probs)) * 100.0

            if emergency_hit:
                pred_specialty = "Urgent Emergency Care"
                st.markdown(
                    """
                    <div class="emergency-box">
                        <strong>URGENT TRIAGE ALERT:</strong> High severity or red-flag symptoms detected.
                        Please proceed immediately to the Emergency Department or call emergency services rather than
                        waiting for a routine clinic booking.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            slot_window = (
                "Immediate / Next Available Emergency Bay"
                if pred_specialty == "Urgent Emergency Care"
                else f"{preferred_date.strftime('%A, %b %d, %Y')} — 10:30 AM"
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <h4 style="margin-top:0; color:#0F766E;">Recommended Specialty: {pred_specialty}</h4>
                    <p style="color:#0B5650;"><strong>Model Confidence:</strong> {confidence:.1f}%</p>
                    <p style="color:#0B5650;"><strong>Suggested Slot:</strong> {slot_window}</p>
                    <p style="margin-bottom:0; color:#0B5650;"><strong>Booking Reference:</strong> CP-APT-{str(uuid.uuid4())[:6].upper()}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            prob_df = pd.DataFrame(
                {"Specialty": model.classes_, "Probability (%)": np.round(probs * 100, 1)}
            ).sort_values("Probability (%)", ascending=False)
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Module B: Insurance Verification & Co-Pay Estimator")
    st.write("Check estimated coverage, remaining deductible impact, and expected co-pay before your visit.")

    b1, b2 = st.columns(2)
    with b1:
        policy_id = st.text_input("Insurance Policy / Member ID", value="POL-884210")
        tier = st.selectbox("Coverage Tier", ["Bronze", "Silver", "Gold", "Platinum"], index=1)
        in_network = st.radio("Hospital Network Status", ["In-Network", "Out-of-Network"], horizontal=True)
    with b2:
        procedure_type = st.selectbox(
            "Requested Service / Procedure",
            [
                "Specialist Consultation",
                "Diagnostic Blood & Lab Panel",
                "X-Ray / Imaging Scan",
                "Urgent Care Evaluation",
            ],
        )
        estimated_charge = st.number_input(
            "Estimated Procedure Charge (SAR)", min_value=50.0, max_value=50000.0, value=650.0, step=50.0
        )
        deductible_met = st.number_input(
            "Annual Deductible Already Met (SAR)", min_value=0.0, max_value=10000.0, value=300.0, step=50.0
        )

    if st.button("Verify Coverage & Estimate Co-Pay", type="primary"):
        cleaned_policy = (policy_id or "").strip()
        if len(cleaned_policy) < 5:
            st.error("Invalid Insurance Policy ID: Please enter a valid policy identifier (at least 5 characters).")
        else:
            tier_copay_rate = {"Bronze": 0.30, "Silver": 0.20, "Gold": 0.10, "Platinum": 0.05}[tier]
            annual_deductible = {"Bronze": 1500.0, "Silver": 1000.0, "Gold": 500.0, "Platinum": 0.0}[tier]
            network_multiplier = 1.0 if in_network == "In-Network" else 1.5

            remaining_deductible = max(0.0, annual_deductible - deductible_met)
            deductible_applied = min(estimated_charge, remaining_deductible)
            post_deductible_base = max(0.0, estimated_charge - deductible_applied)
            copay_amount = round(post_deductible_base * tier_copay_rate * network_multiplier, 2)
            total_patient_est = round(deductible_applied + copay_amount, 2)
            insurer_est = round(max(0.0, estimated_charge - total_patient_est), 2)

            approval_prob = 92 if in_network == "In-Network" else 68
            if procedure_type == "X-Ray / Imaging Scan" and tier == "Bronze":
                approval_prob -= 10

            st.markdown(
                f"""
                <div class="result-card">
                    <h4 style="margin-top:0; color:#0F766E;">Coverage Estimate for Policy {cleaned_policy.upper()}</h4>
                    <p style="color:#0B5650;"><strong>Estimated Approval Likelihood:</strong> {approval_prob}% ({tier} • {in_network})</p>
                    <p style="color:#0B5650;"><strong>Deductible Applied Now:</strong> {deductible_applied:.2f} SAR | <strong>Co-Pay Share:</strong> {copay_amount:.2f} SAR</p>
                    <p style="color:#0B5650;"><strong>Estimated Patient Out-of-Pocket Total:</strong> {total_patient_est:.2f} SAR</p>
                    <p style="margin-bottom:0; color:#0B5650;"><strong>Estimated Insurer Coverage:</strong> {insurer_est:.2f} SAR</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab3:
    st.subheader("Module C: Lab Report Plain-Language Translator & Flag Detector")
    st.write("Paste lab values or upload a `.txt`, `.csv`, or `.pdf` report to flag abnormal markers and get plain-language explanations.")

    file_error = None
    uploaded_file = st.file_uploader("Upload Lab Report (.txt, .csv, .pdf)", type=["txt", "csv", "pdf"])
    if uploaded_file is not None and uploaded_file.name != st.session_state["last_uploaded_file_name"]:
        st.session_state["last_uploaded_file_name"] = uploaded_file.name
        try:
            st.session_state["lab_report_text"] = extract_uploaded_text(uploaded_file)
        except ValueError as err:
            file_error = str(err)

    if st.button("Load Sample Lab Report"):
        st.session_state["lab_report_text"] = SAMPLE_LAB_REPORT
        file_error = None

    if file_error:
        st.error(f"File Upload Error: {file_error}")

    lab_text = st.text_area(
        "Lab Report Text (Format: Biomarker: Value Unit)",
        key="lab_report_text",
        height=140,
        placeholder="Example:\nHemoglobin: 10.6 g/dL\nGlucose: 92 mg/dL",
    )

    if st.button("Analyze Lab Report", type="primary"):
        if detect_emergency_text(lab_text):
            st.markdown(
                """
                <div class="emergency-box">
                    <strong>CRITICAL SYMPTOM / REPORT NOTE DETECTED:</strong> Please contact your physician or
                    urgent care team promptly regarding any critical values or acute symptoms.
                </div>
                """,
                unsafe_allow_html=True,
            )

        findings = parse_lab_lines(lab_text)
        if not findings:
            st.warning(
                "No structured lab values could be parsed from the input. Try using the 'Load Sample Lab Report' "
                "button or formatting lines like 'Hemoglobin: 10.6 g/dL'."
            )
        else:
            findings_df = pd.DataFrame(findings)
            st.dataframe(findings_df, use_container_width=True, hide_index=True)

            flagged = [f for f in findings if "Flagged" in f["Status"]]
            st.markdown("### Plain-Language Summary")
            if flagged:
                flagged_names = ", ".join([f"{item['Biomarker']} ({item['Status']})" for item in flagged])
                summary_text = (
                    f"Out of {len(findings)} parsed lab markers, {len(flagged)} marker(s) were flagged outside "
                    f"standard reference ranges: {flagged_names}. Flagged numbers do not automatically confirm a "
                    f"specific diagnosis and should be reviewed with your ordering clinician alongside your symptoms. "
                    f"Suggested questions for your doctor: (1) Could these results relate to my current symptoms or "
                    f"medications? (2) Do I need repeat testing or follow-up labs?"
                )
            else:
                summary_text = (
                    f"All {len(findings)} parsed lab markers fall within the listed reference ranges. "
                    f"Always review results with your healthcare provider to interpret them in your full clinical context. "
                    f"Suggested question for your doctor: Do any borderline numbers warrant monitoring at my next checkup?"
                )

            llm_reply = generate_llm_explanation(
                f"Explain these lab findings clearly for a patient without diagnosing:\n{findings_df.to_string(index=False)}",
                openai_key,
            )
            st.info(llm_reply if llm_reply else summary_text)

with tab4:
    st.subheader("Module D: Conditional Sick Leave Certificate Generator")
    st.write("Draft a structured, verifiable sick leave summary aligned with visit type, severity, and rest-day guidelines.")

    d1, d2 = st.columns(2)
    with d1:
        diagnosis_note = st.text_input("Clinical Reason / Diagnosis Summary", value="Acute viral upper respiratory illness")
        visit_type = st.selectbox("Visit Type", ["Outpatient Clinic Visit", "Telehealth Consultation", "Emergency / Urgent Visit"])
        severity_level = st.selectbox("Condition Severity", ["Mild", "Moderate", "Severe"])
    with d2:
        start_leave_date = st.date_input("Requested Start Date", value=date.today())
        requested_days = st.number_input("Requested Rest Duration (Days)", min_value=1, max_value=30, value=2)
        attending_physician = st.text_input("Reviewing Physician Name (For Sign-Off)", value="Dr. Sarah Mitchell, MD")

    if st.button("Generate Draft Sick Leave Summary", type="primary"):
        if not diagnosis_note.strip() or len(diagnosis_note.strip()) < 4:
            st.error("Please provide a clear clinical reason or diagnosis summary before generating a sick leave draft.")
        else:
            max_allowed_days = {"Mild": 3, "Moderate": 5, "Severe": 10}[severity_level]
            if visit_type == "Telehealth Consultation" and severity_level == "Severe":
                max_allowed_days = min(max_allowed_days, 3)

            policy_adjusted = requested_days > max_allowed_days
            approved_days = min(int(requested_days), max_allowed_days)
            end_leave_date = start_leave_date + timedelta(days=max(0, approved_days - 1))
            cert_id = f"SL-{str(uuid.uuid4())[:8].upper()}"

            if policy_adjusted:
                st.warning(
                    f"Policy Guideline Cap Applied: Requested {requested_days} day(s) exceeds the standard "
                    f"{max_allowed_days}-day draft guideline for a {severity_level.lower()} {visit_type.lower()}. "
                    f"Draft adjusted to {approved_days} day(s) pending physician override/approval."
                )

            cert_text = (
                "CAREPULSE AI - DRAFT SICK LEAVE CERTIFICATE SUMMARY\n"
                "--------------------------------------------------\n"
                f"Verification ID    : {cert_id}\n"
                f"Status             : DRAFT - PENDING PHYSICIAN AUTHORIZATION\n"
                f"Patient Name       : {patient_name}\n"
                f"Visit Type         : {visit_type}\n"
                f"Clinical Summary   : {diagnosis_note.strip()}\n"
                f"Severity Level     : {severity_level}\n"
                f"Recommended Rest   : {approved_days} day(s) ({start_leave_date} to {end_leave_date})\n"
                f"Reviewing Clinician: {attending_physician}\n"
                "--------------------------------------------------\n"
                "Note: This AI-assisted draft requires licensed clinician verification "
                "and official hospital issuance to serve as a formal leave record."
            )

            st.code(cert_text, language="text")
            st.download_button(
                label="Download Sick Leave Draft (.txt)",
                data=cert_text,
                file_name=f"sick_leave_draft_{cert_id}.txt",
                mime="text/plain",
            )