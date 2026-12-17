from pypdf import PdfReader

for number, page in enumerate(PdfReader("notes.pdf").pages, start=1):
    words = (page.extract_text() or "").split()
    print(number, " ".join(words[:15]))