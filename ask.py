import json, os, time, urllib.request, urllib.error
import numpy as np
from pypdf import PdfReader

URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"

def embed(text):
    body = {"model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": text}]}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {
        "Content-Type": "application/json",
        "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    while True:
        try:
            with urllib.request.urlopen(req) as res:
                v = np.array(json.load(res)["embedding"]["values"])
            return v / np.linalg.norm(v)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            print("Rate limit, waiting 60 seconds...")
            time.sleep(60)

chunks = []
for page_no, page in enumerate(PdfReader("notes.pdf").pages, start=1):
    words = (page.extract_text() or "").split()
    for i in range(0, len(words), 120):
        chunks.append((page_no, " ".join(words[i:i + 150])))

if os.path.exists("vectors.npy"):
    vectors = np.load("vectors.npy")
else:
    print("Preparing notes, first time only...")
    vectors = np.array([embed(text) for _, text in chunks])
    np.save("vectors.npy", vectors)

question = input("Ask: ")
scores = vectors @ embed(question)
top = scores.argsort()[::-1][:3]
context = "\n\n".join(f"[Page {chunks[i][0]}] {chunks[i][1]}" for i in top)

prompt = f"""Answer in simple words using only the notes below.
Mention the page number. If the answer is not there, say "Not in the notes".

Notes:
{context}

Question: {question}"""

req = urllib.request.Request(
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
    json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode(),

    {"Content-Type": "application/json",
     "x-goog-api-key": os.environ["GEMINI_API_KEY"]})

with urllib.request.urlopen(req) as res:
    parts = json.load(res)["candidates"][0]["content"]["parts"]
print("\n" + "".join(p.get("text", "") for p in parts))