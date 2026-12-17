\# AI Exam-Prep Assistant

Ask questions about your notes and get simple answers with page numbers.



\## How it works

PDF -> chunks -> embeddings -> top 3 matches -> AI answer



\## Results (one chapter, 35 questions, correct page in top 3)

\- Semantic search: 33/35

\- Word matching: 23/35



\## How to run

1\. pip install -r requirements.txt

2\. Set GEMINI\_API\_KEY

3\. Add your own notes.pdf

4\. python ask.py (first time only prepares the notes)

5\. streamlit run app.py

