import json, os, urllib.request
import numpy as np
import streamlit as st
from kb import embed, load_kb

def generate(prompt):
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
        json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode(),
        {"Content-Type": "application/json",
         "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    with urllib.request.urlopen(req) as res:
        parts = json.load(res)["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)

@st.cache_data
def load():
    return load_kb()

st.title("AI Exam-Prep Assistant")
chunks, vectors = load()
question = st.text_input("Ask a question from your notes")

if question:
    top = (vectors @ embed(question)).argsort()[::-1][:3]
    context = "\n\n".join(
        f"[{chunks[i][0]}, page {chunks[i][1]}] {chunks[i][2]}" for i in top)
    prompt = ("Answer in simple words using only these notes. "
              "Mention the file and page. "
              'If the answer is not there, say "Not in the notes".\n\n'
              f"{context}\n\nQuestion: {question}")
    st.write(generate(prompt))

    with st.expander("Sources"):
        for i in top:
            st.write(f"**{chunks[i][0]}, page {chunks[i][1]}:** {chunks[i][2]}")