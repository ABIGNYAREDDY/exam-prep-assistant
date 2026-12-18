import glob, json, os, time, urllib.request, urllib.error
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

def load_kb():
    chunks, all_vectors = [], []
    for path in sorted(glob.glob("notes*.pdf")):
        file_chunks = []
        for page_no, page in enumerate(PdfReader(path).pages, start=1):
            words = (page.extract_text() or "").split()
            for i in range(0, len(words), 120):
                file_chunks.append((path, page_no, " ".join(words[i:i + 150])))
        cache = path + ".npy"
        if os.path.exists(cache):
            vectors = np.load(cache)
        else:
            print(f"Preparing {path}...")
            vectors = np.array([embed(t) for _, _, t in file_chunks])
            np.save(cache, vectors)
        chunks += file_chunks
        all_vectors.append(vectors)
        vectors = np.vstack(all_vectors)
    keep = [i for i, c in enumerate(chunks) if len(c[2].split()) >= 10]
    return [chunks[i] for i in keep], vectors[keep]

if __name__ == "__main__":
    chunks, vectors = load_kb()
    print("Ready:", len(chunks), "chunks from", len(set(c[0] for c in chunks)), "files")