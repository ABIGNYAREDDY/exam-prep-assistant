import json, os, urllib.request
import numpy as np
import streamlit as st
from pypdf import PdfReader

BASE = "https://generativelanguage.googleapis.com/v1beta/models/"

def call(model_action, body):
    req = urllib.request.Request(BASE + model_action, json.dumps(body).encode(), {
        "Content-Type": "application/json",
        "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    with urllib.request.urlopen(req) as res:
        return json.load(res)

@st.cache_data
def load():

    chunks = []
    for page_no, page in enumerate(PdfReader("notes.pdf").pages, start=1):
        words = (page.extract_text() or "").split()
        for i in range(0, len(words), 120):
            chunks.append((page_no, " ".join(words[i:i + 150])))
    return chunks, np.load("vectors.npy")

st.title("AI Exam-Prep Assistant")
chunks, vectors = load()
question = st.text_input("Ask a question from your notes")

if question:
    result = call("gemini-embedding-001:embedContent",
                  {"model": "models/gemini-embedding-001",
                   "content": {"parts": [{"text": question}]}})
    q = np.array(result["embedding"]["values"])

    top = (vectors @ (q / np.linalg.norm(q))).argsort()[::-1][:3]
    context = "\n\n".join(f"[Page {chunks[i][0]}] {chunks[i][1]}" for i in top)

    prompt = ("Answer in simple words using only these notes. Mention the page. "
              'If the answer is not there, say "Not in the notes".\n\n'
              f"{context}\n\nQuestion: {question}")
    result = call("gemini-3.5-flash-lite:generateContent",
                  {"contents": [{"parts": [{"text": prompt}]}]})
    parts = result["candidates"][0]["content"]["parts"]
    st.write("".join(p.get("text", "") for p in parts))

    with st.expander("Sources"):
        for i in top:
            st.write(f"**Page {chunks[i][0]}:** {chunks[i][1]}")