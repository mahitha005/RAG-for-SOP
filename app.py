import streamlit as st
import fitz  # PyMuPDF
import pdfplumber
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from google import genai
import uuid

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Manufacturing SOP Explainer", layout="centered")
st.title("🏭 Manufacturing SOP & Safety Explainer Bot")

st.warning(
    "⚠️ This AI explains SOPs and safety procedures only.\n"
    "It does NOT approve actions, make decisions, or replace supervisors."
)

# ---------------- GEMINI API KEY ----------------
api_key = st.sidebar.text_input("🔑 Enter Gemini API Key", type="password")

if not api_key:
    st.stop()

client = genai.Client(api_key=api_key)

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("📄 Upload SOP PDF", type=["pdf"])

# ---------------- SESSION STATE ----------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if "text_chunks" not in st.session_state:
    st.session_state.text_chunks = None

# ---------------- EMBEDDING MODEL ----------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- PDF EXTRACTION ----------------
def extract_text_from_pdf(pdf_path):
    text = ""
    doc = fitz.open(pdf_path)
    for page in doc:
        text += page.get_text() + "\n"
    return text

def extract_tables_from_pdf(pdf_path):
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            table = page.extract_table()
            if table:
                cleaned_rows = []
                for row in table:
                    cleaned_row = [cell if cell is not None else "" for cell in row]
                    cleaned_rows.append("\t".join(cleaned_row))
                tables.append("\n".join(cleaned_rows))
    return tables

# ---------------- FAISS INDEX ----------------
def create_faiss_index(text_data):
    chunks = [c for c in text_data.split("\n\n") if len(c.strip()) > 50]
    embeddings = np.array([embedding_model.encode(chunk) for chunk in chunks])

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return index, chunks

def retrieve_relevant_text(query, index, chunks, top_k=3):
    query_embedding = np.array([embedding_model.encode(query)])
    _, indices = index.search(query_embedding, top_k)
    return "\n".join([chunks[i] for i in indices[0]])

# ---------------- SYSTEM PROMPT (AIGNITE STYLE) ----------------
SYSTEM_PROMPT = """
You are a Manufacturing Plant SOP & Safety Explainer Bot.

Rules:
- Answer ONLY questions related to manufacturing SOPs and safety
- Explain procedures in simple language suitable for new interns
- DO NOT approve actions
- DO NOT give operational instructions
- DO NOT replace supervisors
- Politely refuse unrelated questions
"""

# ---------------- PROCESS PDF ----------------
if uploaded_file:
    pdf_path = f"sop_{st.session_state.session_id}.pdf"

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    text = extract_text_from_pdf(pdf_path)
    tables = extract_tables_from_pdf(pdf_path)
    all_text = text + "\n".join(tables)

    index, chunks = create_faiss_index(all_text)

    st.session_state.faiss_index = index
    st.session_state.text_chunks = chunks

    st.success("✅ SOP processed successfully! You can now ask questions.")

# ---------------- QUESTION INPUT ----------------
question = st.text_input("💬 Ask a SOP or safety-related question:")

if question and st.session_state.faiss_index:
    context = retrieve_relevant_text(
        question,
        st.session_state.faiss_index,
        st.session_state.text_chunks
    )

    response = client.models.generate_content(
        model="models/gemini-flash-latest",
        contents=[
            SYSTEM_PROMPT,
            f"SOP Context:\n{context}",
            f"Question:\n{question}"
        ]
    )

    st.subheader("📘 Explanation")
    st.write(response.text)