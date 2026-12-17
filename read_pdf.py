from pypdf import PdfReader

def load_chunks(path, size=150, overlap=30):
    chunks = []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        words = (page.extract_text() or "").split()
        for i in range(0, len(words), size - overlap):
            chunks.append((page_no, " ".join(words[i:i + size])))
    return chunks

chunks = load_chunks("notes.pdf")
print("Chunks:", len(chunks))
if chunks:
    print(chunks[0])