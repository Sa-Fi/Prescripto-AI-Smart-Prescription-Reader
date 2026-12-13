import os
import io
import json
import sqlite3
from datetime import datetime
from typing import List

import cv2
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"F:\OCR\tesseract.exe"
# =========================================================
# APP CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="MediScan AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "prescriptions.db")
os.makedirs(DATA_DIR, exist_ok=True)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# =========================================================
# PYDANTIC SCHEMAS
# =========================================================

class Medicine(BaseModel):
    medicine_name: str = "Not mentioned"
    strength: str = "Not mentioned"
    dosage: str = "Not mentioned"
    frequency: str = "Not mentioned"
    duration: str = "Not mentioned"
    instructions: str = "Not mentioned"
    needs_review: bool = True


class Prescription(BaseModel):
    patient_name: str = "Not mentioned"
    age: str = "Not mentioned"
    gender: str = "Not mentioned"
    prescription_date: str = "Not mentioned"
    doctor_name: str = "Not mentioned"
    doctor_qualification: str = "Not mentioned"
    diagnosis: str = "Not mentioned"
    medicines: List[Medicine] = Field(default_factory=list)
    medical_tests: List[str] = Field(default_factory=list)
    additional_instructions: List[str] = Field(default_factory=list)
    unclear_information: List[str] = Field(default_factory=list)


class DiagnosisExplanation(BaseModel):
    diagnosis_term: str
    explanation: str


class MedicineExplanation(BaseModel):
    medicine_name: str
    active_ingredient: str
    medicine_category: str
    general_function: str
    common_uses: List[str]
    possible_prescription_purpose: str
    common_precautions: List[str]
    identification_status: str
    needs_pharmacist_verification: bool


class TestExplanation(BaseModel):
    test_name: str
    what_it_measures: str
    possible_purpose: str
    identification_status: str


class MedicalAnalysis(BaseModel):
    diagnosis_explanations: List[DiagnosisExplanation]
    medicine_explanations: List[MedicineExplanation]
    total_tests: int
    test_explanations: List[TestExplanation]
    overall_notes: List[str]


# =========================================================
# DATABASE
# =========================================================

def init_database():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prescriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_id TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                image_name TEXT,
                patient_name TEXT,
                diagnosis TEXT,
                report_json TEXT NOT NULL
            )
        """)
        conn.commit()


def save_record(record):
    prescription = record["prescription_information"]
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO prescriptions
            (record_id, created_at, image_name, patient_name, diagnosis, report_json)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            record["version_information"]["record_id"],
            record["version_information"]["processing_date"],
            record["image_information"]["filename"],
            prescription.get("patient_name", "Not mentioned"),
            prescription.get("diagnosis", "Not mentioned"),
            json.dumps(record, ensure_ascii=False)
        ))
        conn.commit()


def get_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("""
            SELECT record_id, created_at, image_name, patient_name, diagnosis
            FROM prescriptions
            ORDER BY id DESC
        """, conn)


def get_record(record_id):
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT report_json FROM prescriptions WHERE record_id = ?",
            (record_id,)
        ).fetchone()
    return json.loads(row[0]) if row else None


# =========================================================
# IMAGE PREPROCESSING AND OCR
# =========================================================

def preprocess_image(pil_image):
    image_array = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    height, width = gray.shape
    if width < 1500:
        scale = 1500 / width
        gray = cv2.resize(
            gray, None, fx=scale, fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    processed = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 11
    )
    return processed


def extract_ocr_text(processed_image):
    # OCR is supporting evidence only; the original image is also sent to Gemini.
    return pytesseract.image_to_string(
        processed_image,
        config="--oem 3 --psm 6"
    )


# =========================================================
# GEMINI PROCESSING
# =========================================================

def get_api_key():
    key = os.getenv("GOOGLE_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GOOGLE_API_KEY", "")
        except Exception:
            key = ""
    return key


def extract_prescription(client, model_name, image_bytes, ocr_text):
    prompt = f"""
You are a prescription information extraction assistant.
Read the original prescription image carefully. Use OCR as supporting evidence.

OCR TEXT:
{ocr_text}

Extract patient name, age, gender, prescription date, doctor name,
doctor qualification, diagnosis, every medicine's name, strength, dosage,
frequency, duration and instructions, medical tests, additional instructions,
and unclear information.

Rules:
- Extract only what is visible in the prescription.
- Never invent or guess missing information.
- Use "Not mentioned" if a field is absent.
- Use "Not clearly written" if visible but unreadable.
- Set needs_review=true when a medicine identity or its details are uncertain.
- Preserve dosage and frequency as written; do not reinterpret them.
- Do not give treatment advice.
"""
    response = client.models.generate_content(
        model=model_name,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
            prompt
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Prescription,
            temperature=0
        )
    )

    if response.parsed is not None:
        return response.parsed
    return Prescription.model_validate_json(response.text)


def explain_prescription(client, model_name, prescription):
    prescription_json = prescription.model_dump_json(indent=2)

    prompt = f"""
You are a cautious medical information explanation assistant.
Write all explanation values in clear, simple Bangla.

PRESCRIPTION DATA:
{prescription_json}

Provide:
- Explanation of each diagnosis term.
- For each medicine: active ingredient only if reliably identifiable,
  category, general function, common uses, possible purpose in this
  prescription, common precautions, identification status and whether
  pharmacist verification is needed.
- For each explicitly listed medical test: what it measures and its
  possible purpose.
- Total number of explicitly listed tests.
- Overall safety notes.

Rules:
- Do not guess an unknown active ingredient or brand composition.
- If uncertain, say "যাচাই করা যায়নি".
- Do not invent tests or medicine details.
- Do not claim a possible purpose is certain.
- Do not recommend starting, stopping, or changing any medicine or dose.
- Explain that unclear medicine details must be verified by a doctor
  or pharmacist.
- Count only tests present in the extracted prescription.
"""
    response = client.models.generate_content(
        model=model_name,
        contents=[prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=MedicalAnalysis,
            temperature=0
        )
    )

    if response.parsed is not None:
        analysis = response.parsed
    else:
        analysis = MedicalAnalysis.model_validate_json(response.text)

    # Keep the count consistent with the actual extracted test list.
    analysis.total_tests = len(prescription.medical_tests)
    return analysis


# =========================================================
# DISPLAY HELPERS
# =========================================================

def show_report(report):
    p = report["prescription_information"]
    a = report["medical_explanations"]

    st.subheader("Patient Information")
    patient_df = pd.DataFrame([{
        "Patient Name": p.get("patient_name"),
        "Age": p.get("age"),
        "Gender": p.get("gender"),
        "Prescription Date": p.get("prescription_date"),
        "Doctor Name": p.get("doctor_name"),
        "Doctor Qualification": p.get("doctor_qualification"),
        "Diagnosis": p.get("diagnosis")
    }])
    st.dataframe(patient_df, use_container_width=True, hide_index=True)

    st.subheader("Medicine Information")
    medicines = p.get("medicines", [])
    if medicines:
        st.dataframe(pd.DataFrame(medicines), use_container_width=True, hide_index=True)
    else:
        st.info("No medicines were extracted.")

    st.subheader("Diagnosis Explanation")
    for item in a.get("diagnosis_explanations", []):
        with st.expander(item.get("diagnosis_term", "Diagnosis")):
            st.write(item.get("explanation", ""))

    st.subheader("Medicine Explanations")
    for item in a.get("medicine_explanations", []):
        with st.expander(item.get("medicine_name", "Medicine")):
            st.write("**Active ingredient:**", item.get("active_ingredient"))
            st.write("**Category:**", item.get("medicine_category"))
            st.write("**General function:**", item.get("general_function"))
            st.write("**Common uses:**", ", ".join(item.get("common_uses", [])))
            st.write("**Possible purpose:**", item.get("possible_prescription_purpose"))
            st.write("**Precautions:**", ", ".join(item.get("common_precautions", [])))
            st.write("**Identification:**", item.get("identification_status"))
            if item.get("needs_pharmacist_verification"):
                st.warning("এই ওষুধের পরিচয় pharmacist দিয়ে যাচাই করুন।")

    st.subheader("Medical Tests")
    st.metric("Total tests extracted", a.get("total_tests", 0))
    tests = a.get("test_explanations", [])
    if tests:
        st.dataframe(pd.DataFrame(tests), use_container_width=True, hide_index=True)
    else:
        st.info("No medical tests were mentioned in the extracted prescription.")

    st.subheader("Additional Instructions")
    for instruction in p.get("additional_instructions", []):
        st.write("- ", instruction)

    st.subheader("Unclear Information")
    unclear = p.get("unclear_information", [])
    if unclear:
        for item in unclear:
            st.warning(item)
    else:
        st.write("No unclear information was flagged.")

    st.subheader("Overall Notes")
    for note in a.get("overall_notes", []):
        st.write("- ", note)


# =========================================================
# MAIN STREAMLIT UI
# =========================================================

init_database()

st.title("🩺 MediScan AI")
st.caption("AI-powered prescription information extraction and explanation")
st.write(
    "Upload a prescription image to extract patient details, medicines, "
    "diagnosis and tests, then generate a structured report."
)

with st.sidebar:
    st.header("Settings")
    model_name = st.text_input(
        "Gemini model name",
        value=DEFAULT_MODEL,
        help="Use a vision-capable Gemini model available to your API key."
    )
    st.divider()
    st.caption("MediScan AI · Version 1.0")
    st.caption("Always verify extracted medicine details with a qualified professional.")

tab_upload, tab_history = st.tabs(["📤 Upload Prescription", "🗂️ Prescription History"])

with tab_upload:
    uploaded_file = st.file_uploader(
        "Choose a prescription image",
        type=["png", "jpg", "jpeg", "webp"],
        help="Upload a clear, well-lit image of the prescription."
    )

    if uploaded_file:
        image_bytes = uploaded_file.getvalue()
        try:
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            st.image(pil_image, caption="Uploaded prescription", use_container_width=True)

            if st.button("🔍 Process Prescription", type="primary", use_container_width=True):
                api_key = get_api_key()

                if not api_key:
                    st.error(
                        "GOOGLE_API_KEY পাওয়া যায়নি। .streamlit/secrets.toml "
                        "ফাইলে key যোগ করুন অথবা GOOGLE_API_KEY environment variable সেট করুন।"
                    )
                elif not model_name.strip():
                    st.error("Please enter a Gemini model name.")
                else:
                    try:
                        client = genai.Client(api_key=api_key)

                        with st.status("Processing prescription...", expanded=True) as status:
                            st.write("1/5: Preprocessing image...")
                            processed = preprocess_image(pil_image)

                            st.write("2/5: Running OCR...")
                            try:
                                ocr_text = extract_ocr_text(processed)
                            except Exception as ocr_error:
                                ocr_text = ""
                                st.warning(
                                    "Tesseract OCR could not run. Gemini will still "
                                    "analyze the original image. Details: " + str(ocr_error)
                                )

                            st.write("3/5: Extracting structured prescription data...")
                            prescription = extract_prescription(
                                client, model_name.strip(), image_bytes, ocr_text
                            )

                            st.write("4/5: Generating Bangla medical explanations...")
                            analysis = explain_prescription(
                                client, model_name.strip(), prescription
                            )

                            created_at = datetime.now().astimezone().isoformat()
                            record_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

                            report = {
                                "project": "MediScan AI",
                                "version_information": {
                                    "project_version": "1.0",
                                    "model_name": model_name.strip(),
                                    "processing_date": created_at,
                                    "record_id": record_id
                                },
                                "image_information": {
                                    "filename": uploaded_file.name,
                                    "width": pil_image.width,
                                    "height": pil_image.height
                                },
                                "ocr_text": ocr_text,
                                "prescription_information": prescription.model_dump(),
                                "medical_explanations": analysis.model_dump()
                            }

                            st.write("5/5: Saving record to local SQLite database...")
                            save_record(report)

                            status.update(
                                label="Prescription processing completed!",
                                state="complete",
                                expanded=False
                            )

                        st.session_state["latest_report"] = report
                        st.success("Prescription processed and saved successfully.")

                    except Exception as e:
                        st.error(f"Processing failed: {e}")
                        st.info(
                            "Check your API key, model access, internet connection, "
                            "and Tesseract installation."
                        )

        except Exception as e:
            st.error(f"Could not open this image: {e}")

    if st.session_state.get("latest_report"):
        st.divider()
        report = st.session_state["latest_report"]
        show_report(report)

        json_bytes = json.dumps(
            report, ensure_ascii=False, indent=4
        ).encode("utf-8")

        p = report["prescription_information"]
        medicine_df = pd.DataFrame(p.get("medicines", []))
        test_df = pd.DataFrame(
            report["medical_explanations"].get("test_explanations", [])
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            st.download_button(
                "⬇️ Download JSON",
                data=json_bytes,
                file_name=f"mediscan_{report['version_information']['record_id']}.json",
                mime="application/json",
                use_container_width=True
            )
        with col2:
            st.download_button(
                "⬇️ Download Medicines CSV",
                data=medicine_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="medicines.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col3:
            st.download_button(
                "⬇️ Download Tests CSV",
                data=test_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="medical_tests.csv",
                mime="text/csv",
                use_container_width=True
            )

with tab_history:
    st.subheader("Saved Prescription Records")
    history = get_history()

    if history.empty:
        st.info("No prescription records saved yet.")
    else:
        st.dataframe(history, use_container_width=True, hide_index=True)

        record_options = history["record_id"].tolist()
        selected_id = st.selectbox(
            "Select a record to view",
            record_options,
            format_func=lambda rid: (
                f"{rid} — "
                f"{history.loc[history['record_id'] == rid, 'patient_name'].iloc[0]}"
            )
        )

        if st.button("View Selected Prescription"):
            selected_report = get_record(selected_id)
            if selected_report:
                st.session_state["history_report"] = selected_report

        if st.session_state.get("history_report"):
            st.divider()
            show_report(st.session_state["history_report"])
            history_json = json.dumps(
                st.session_state["history_report"],
                ensure_ascii=False,
                indent=4
            ).encode("utf-8")
            st.download_button(
                "⬇️ Download selected record JSON",
                data=history_json,
                file_name=f"{selected_id}.json",
                mime="application/json"
            )

st.divider()
st.caption(
    "Disclaimer: MediScan AI is an information-extraction tool, not a medical "
    "decision system. OCR and AI may misread handwriting. Verify all medicine "
    "names, strengths, doses and instructions with a doctor or pharmacist."
)
