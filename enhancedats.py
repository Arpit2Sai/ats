# ATS.py – Updated with UI/UX of testartifactsfrontend.py
import os
import re
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
import PyPDF2 as pdf
from sklearn.feature_extraction.text import CountVectorizer
from langchain_openai import ChatOpenAI

# ------------------------------------------------------------
# Load Environment & Page Setup
# ------------------------------------------------------------
load_dotenv()
DEFAULT_API_KEY = os.getenv("OPENAI_API_KEY", "")

st.set_page_config(
    page_title="ATS Resume Expert",
    page_icon="📄",
    layout="wide"
)

# ------------------------------------------------------------
# Sidebar Settings (MATCHES testartifactsfrontend.py)
# ------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")

    api_key = st.text_input(
        "OpenAI API Key",
        value=DEFAULT_API_KEY,
        type="password",
        help="Pulled from .env if present. Overrides accepted."
    )

    model = st.selectbox("Model", ["gpt-4o", "gpt-4o-mini"])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05)

    save_files = st.checkbox("Save outputs to server folder", value=False)
    save_dir = st.text_input("Save directory", value="outputs")

    st.caption("Outputs are also available as downloads from the UI.")

if not api_key:
    st.warning("Please provide an OpenAI API key in the sidebar.")
    st.stop()

# ------------------------------------------------------------
# Cached LLM Init (same pattern as testartifactsfrontend)
# ------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_llm(_api_key: str, _model: str, _temperature: float):
    return ChatOpenAI(
        api_key=_api_key,
        model=_model,
        temperature=_temperature
    )

llm = get_llm(api_key, model, temperature)

# ------------------------------------------------------------
# ATS Prompt Template (Original Functionality Preserved)
# ------------------------------------------------------------
PROMPT_TEMPLATE = """
Job Description: {job_description}
Resume: {resume_text}
JD Match: {jd_match}%

As an ATS scanner and a Technical HR Manager, please provide an analysis of the resume based on the job description with the following details:
- JD Match: {jd_match}%
- Experience: [years]
- Skills Missing: [skills missing keywords]
- Overall Summary: [brief summary]
- Position Match: {position_match}
"""

# ------------------------------------------------------------
# Helper Functions (Unchanged Logic)
# ------------------------------------------------------------
def llm_analysis(job_description: str, resume_text: str, jd_match: float, position_match: str) -> str:
    prompt = PROMPT_TEMPLATE.format(
        job_description=job_description,
        resume_text=resume_text,
        jd_match=jd_match,
        position_match=position_match,
    )
    resp = llm.invoke(prompt)
    return resp.content

def input_pdf_text(uploaded_file) -> str:
    reader = pdf.PdfReader(uploaded_file)
    text = []
    for page in reader.pages:
        text.append(page.extract_text() or "")
    return "\n".join(text)

def extract_skills(text: str):
    return set(re.findall(r"\b\w+\b", text.lower()))

def calculate_jd_match(job_description: str, resume: str) -> float:
    jd_vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50)
    _ = jd_vectorizer.fit_transform([job_description])
    jd_skills = set(jd_vectorizer.get_feature_names_out())

    resume_skills = extract_skills(resume)
    match_percentage = (len(jd_skills.intersection(resume_skills)) / len(jd_skills) * 100) if jd_skills else 0
    return round(match_percentage, 2)

def assess_position_match(jd_match: float, resume_text: str, job_description_text: str) -> str:
    jd_vectorizer1 = CountVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50)
    _ = jd_vectorizer1.fit_transform([job_description_text])
    jd_skills = set(jd_vectorizer1.get_feature_names_out())
    resume_skills = extract_skills(resume_text)

    key_skills_present = jd_skills.issubset(resume_skills)
    return "<b style='color: black;'>Yes</b>" if (jd_match >= 38 or key_skills_present) else "<b style='color: black;'>No</b>"

def save_to_file(filename: str, content: str, folder: str):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path

# ------------------------------------------------------------
# UI Layout (MATCHES testartifactsfrontend.py)
# ------------------------------------------------------------
st.title("📄 ATS Resume Expert")

col_left, col_right = st.columns([2, 1], gap="large")

with col_left:
    st.subheader("Upload Documents")

    uploaded_job_description = st.file_uploader(
        "Upload Job Description (PDF)",
        type=["pdf"],
        key="job_description"
    )

    uploaded_resume = st.file_uploader(
        "Upload Your Resume (PDF)",
        type=["pdf"],
        help="Please upload the resume in PDF format"
    )

    if uploaded_job_description:
        st.success("Job Description uploaded successfully.")
    if uploaded_resume:
        st.success("Resume uploaded successfully.")

with col_right:
    st.subheader("Actions")
    run = st.button("🚀 Analyze Resume")

# ------------------------------------------------------------
# Run Analysis
# ------------------------------------------------------------
if run:
    if not uploaded_job_description or not uploaded_resume:
        st.error("Please upload both the job description and the resume.")
        st.stop()

    try:
        job_description_text = input_pdf_text(uploaded_job_description)
        resume_text = input_pdf_text(uploaded_resume)

        jd_match = calculate_jd_match(job_description_text, resume_text)
        position_match = assess_position_match(jd_match, resume_text, job_description_text)

        with st.spinner("Analyzing resume…"):
            result = llm_analysis(job_description_text, resume_text, jd_match, position_match)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Display Output
        st.success("Analysis complete!")

        st.metric("JD Match", f"{jd_match}%")
        st.markdown(f"**Position Match:** {position_match}", unsafe_allow_html=True)

        st.markdown("### 📄 ATS Analysis")
        st.markdown(result, unsafe_allow_html=True)

        # Download Output
        file_bytes = result.encode("utf-8")
        st.download_button(
            "⬇️ Download ATS Analysis",
            data=file_bytes,
            file_name=f"ats_analysis_{ts}.md",
            mime="text/markdown",
        )

        if save_files:
            fname = f"ats_analysis_{ts}.md"
            path = save_to_file(fname, result, folder=save_dir)
            st.caption(f"Saved to `{path}`")

    except Exception as e:
        st.exception(e)

# Footer
st.divider()
st.caption("Built with Streamlit + LangChain OpenAI. No data is persisted unless saving is enabled.")
