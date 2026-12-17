import json, os, re, time, urllib.request, urllib.error
import numpy as np
from pypdf import PdfReader

URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"

tests = [
    ("What qualities are used to compare search methods?", 6),
    ("Which methods search without extra knowledge about the goal?", 9),
    ("Which methods use knowledge about where the goal is?", 10),
    ("Which search explores level by level?", 12),
    ("Which search goes as deep as possible before backtracking?", 14),
    ("Which method proposes a solution and then checks it?", 16),
    ("What makes a good solution generator?", 17),
    ("Which local method keeps moving uphill?", 18),
    ("What is a local maximum?", 20),

    ("Why would someone choose hill climbing?", 23),
    ("How can hill climbing get stuck?", 24),
    ("What are the steps that use an OPEN and CLOSED list to pick the lowest h(n)?", 26),
    ("How do we solve a big task by dividing it into smaller ones?", 29),
    ("What does an arc joining two subtasks mean?", 30),
    ("What is a rule of thumb for solving problems faster?", 31),
    ("How do we solve a problem that has restrictions to satisfy?", 32),
    ("Which strategy reduces the difference between current and goal state?", 34),
    ("Which popular method is a form of best-first search using a star?", 37),
    ("What are the strengths of A star?", 39),
    ("What are the weaknesses of A star?", 40),
    ("Which algorithm works on AND-OR graphs?", 42),
    ("How can knowledge be drawn as a graph of linked nodes?", 50),
    ("Which structure groups related information about an object?", 53),
    ("How is knowledge stored as if-then rules?", 55),
    ("What are statements that are either true or false?", 56),

    ("Which logic extends statements with predicates?", 57),
    ("How is an 'is a' relationship between concepts shown?", 60),
    ("Why do frames make programming easier?", 62),
    ("What is a drawback of the frame system?", 63),
    ("Which proof method first converts facts into first-order logic?", 64),
        ("Which method can waste time going down a wrong branch forever?", 14),
    ("Which approach can switch between going wide and going deep?", 28),
    ("How can one goal need two things at the same time?", 30),
    ("How is the cost calculation of AND-OR search related to A star?", 46),
    ("How do we write that a meat eater eats something?", 58),
]

chunks = []
for page_no, page in enumerate(PdfReader("notes.pdf").pages, start=1):
    words = (page.extract_text() or "").split()
    for i in range(0, len(words), 120):
        chunks.append((page_no, " ".join(words[i:i + 150])))
vectors = np.load("vectors.npy")

def words_of(text):
    return set(re.findall(r"\w+", text.lower()))


def embed(text):
    body = {"model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": text}]}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {
        "Content-Type": "application/json",
        "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    while True:
        try:
            with urllib.request.urlopen(req) as res:
                return np.array(json.load(res)["embedding"]["values"])
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            print("Rate limit, waiting 60 seconds...")
            time.sleep(60)


keyword_hits = ai_hits = 0
for question, page in tests:
    kw = np.array([len(words_of(question) & words_of(t)) for _, t in chunks])
    ai = vectors @ embed(question)
    keyword_hits += page in [chunks[i][0] for i in kw.argsort()[::-1][:3]]
    found = [chunks[i][0] for i in ai.argsort()[::-1][:3]]
    ai_hits += page in found
    if page not in found:
        print("MISS:", question, "| expected", page, "| found", found)

print(f"Keyword: {keyword_hits}/{len(tests)}   AI: {ai_hits}/{len(tests)}")