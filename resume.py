import streamlit as st
from dotenv import load_dotenv
import os
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API")

# Streamlit UI
st.title("📄 Resume Analyzer")
st.write("Upload your resume and get instant feedback!")

uploaded_file = st.file_uploader("Upload Resume (PDF/TXT)", type=["pdf","txt"])
resume_text = None
if uploaded_file:
    resume_text = uploaded_file.read().decode("utf-8", errors="ignore")
    st.text_area("Resume Content", resume_text, height=300)

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.7
)

# Prompt for structured JSON output
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert career coach and ATS evaluator. Always respond in JSON."),
    ("human", """Analyze this resume and return JSON with keys:
    - skills (list)
    - strengths (list)
    - weaknesses (list)
    - ats_score (integer)
    Resume:\n{resume}""")
])

parser = StrOutputParser()
chain = prompt | llm | parser

# Run analysis
if resume_text:
    feedback = chain.invoke({"resume": resume_text})
    try:
        result = json.loads(feedback)

        tab1, tab2, tab3, tab4 = st.tabs(["Skills", "Strengths", "Weaknesses", "ATS Score"])

        with tab1:
            st.write("🛠️ Skills")
            st.write(result.get("skills", []))

        with tab2:
            st.write("💪 Strengths")
            st.write(result.get("strengths", []))

        with tab3:
            st.write("⚠️ Weaknesses")
            st.write(result.get("weaknesses", []))

        with tab4:
            st.write("📊 ATS Score")
            st.progress(result.get("ats_score", 0) / 100.0)  # nice progress bar
            st.write(f"{result.get('ats_score', 0)} / 100")

    except Exception:
        st.write("Could not parse structured output. Raw feedback:")
        st.write(feedback)

# Role matching section
job_role = st.text_input("Target Job Role (e.g., Data Scientist)")
if resume_text and job_role:
    role_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a career coach."),
        ("human", "Compare this resume to the role '{role}' and suggest improvements:\n{resume}")
    ])
    role_chain = role_prompt | llm | parser
    role_feedback = role_chain.invoke({"resume": resume_text, "role": job_role})
    st.subheader("🎯 Role Matching Feedback")
    st.write(role_feedback)
