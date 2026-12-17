import json, os, urllib.request
import numpy as np

URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"

def embed(text):
    body = {"model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": text}]}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {
        "Content-Type": "application/json",
        "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    with urllib.request.urlopen(req) as res:
        v = np.array(json.load(res)["embedding"]["values"])
    return v / np.linalg.norm(v)

notes = ["A stack is last in, first out.",
         "A queue is first in, first out.",
         "Binary search needs a sorted list."]
vectors = np.array([embed(n) for n in notes])

scores = vectors @ embed("Who gets served first in a ticket line?")
print(notes[scores.argmax()])