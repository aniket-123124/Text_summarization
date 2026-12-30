import io
import os
import sqlite3
import tempfile
import docx
import easyocr
import fitz
import nltk
import numpy as np
import pandas as pd
import torch
from nltk.tokenize import sent_tokenize
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

_summarizer = None
_ocr_reader = None


def load_model():
    global _summarizer
    if _summarizer is None:
        device = 0 if torch.cuda.is_available() else -1
        _summarizer = pipeline(
            "text-generation",
            model="Qwen/Qwen2.5-0.5B-Instruct",
            device=device
        )
    return _summarizer


def load_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        _ocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    return _ocr_reader


def extract_text(uploaded_file) -> tuple[str, str]:
    filename = uploaded_file.name.lower()
    file_bytes = uploaded_file.read()

    if filename.endswith((".txt", ".md")):
        return file_bytes.decode("utf-8", errors="ignore"), "general"

    if filename.endswith(".sql"):
        sql_text = file_bytes.decode("utf-8", errors="ignore")
        return sql_text, "tabular"

    if filename.endswith((".db", ".sqlite")):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".db") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            conn = sqlite3.connect(tmp_path)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type = 'table';")
            tables = [row[0] for row in cursor.fetchall()]
            parts = []
            for table in tables:
                df = pd.read_sql_query(f'SELECT * FROM "{table}" LIMIT 15', conn)
                parts.append(
                    f"Table: {table}\nColumns: {list(df.columns)}\nSample:\n{df.to_string(index=False)}"
                )
            conn.close()
            return "\n\n".join(parts), "tabular"
        finally:
            os.remove(tmp_path)

    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
        return _dataframe_to_summary_text(df, filename), "tabular"

    if filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_bytes))
        return _dataframe_to_summary_text(df, filename), "tabular"

    if filename.endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages_text = [page.get_text() for page in doc]
        doc.close()
        return "\n".join(pages_text).strip(), "general"

    if filename.endswith(".docx"):
        doc = docx.Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip()), "general"

    if filename.endswith((".png", ".jpg", ".jpeg", ".webp")):
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        reader = load_ocr_reader()
        results = reader.readtext(np.array(image), detail=0)
        return " ".join(results).strip(), "general"

    raise ValueError(f"Unsupported file format: {filename}")


def _dataframe_to_summary_text(df: pd.DataFrame, name: str) -> str:
    stats = df.describe(include="all").round(2).to_string()
    sample = df.head(10).to_string(index=False)

    return (
        f"File: {name}\n"
        f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n"
        f"Column Names: {list(df.columns)}\n\n"
        f"Summary Statistics:\n{stats}\n\n"
        f"Sample Rows:\n{sample}"
    )


def extractive_summary(text: str, num_sentences: int = 5) -> str:
    sentences = sent_tokenize(text)
    if not sentences:
        return ""
    if len(sentences) <= num_sentences:
        return text

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(sentences)
    similarity = cosine_similarity(tfidf_matrix)
    scores = similarity.sum(axis=1)

    ranked_sentences = np.argsort(scores)[::-1]
    selected_indices = sorted(ranked_sentences[:num_sentences])
    return " ".join(sentences[i] for i in selected_indices)


def chunk_text(text: str, max_words: int = 350, overlap: int = 40) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = start + max_words
        chunks.append(" ".join(words[start:end]))
        start += max_words - overlap
    return chunks


def summarize_text(text: str, mode: str = "general", user_instruction: str = "") -> str:
    generator = load_model()
    if mode == "tabular":
        system_prompt = (
            "You are a data analyst assistant. Summarize the provided table/SQL schema, "
            "key columns, row counts, and notable patterns concisely."
        )
    else:
        system_prompt = (
            "You are a professional text summarization assistant. "
            "Summarize the text clearly and concisely."
        )

    prompt = (
        user_instruction.strip()
        if user_instruction
        else "Summarize this content in simple, concise language:"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{prompt}\n\n{text}"}
    ]

    result = generator(
        messages,
        max_new_tokens=180,
        do_sample=False
    )
    return result[0]["generated_text"][-1]["content"]


def smart_summarize(text: str, mode: str = "general", user_instruction: str = "") -> str:
    """
    Hybrid + Map-Reduce pipeline:
    - Short text -> summarize directly with Qwen.
    - Long text  -> chunk it, summarize each chunk, then combine and summarize once more.
    """
    text = text.strip()
    if not text:
        return "No readable text was found in the input."

    words = text.split()
    if len(words) <= 400:
        return summarize_text(text, mode=mode, user_instruction=user_instruction)

    if mode == "general" and len(words) > 1500:
        text = extractive_summary(text, num_sentences=25)

    chunks = chunk_text(text, max_words=350, overlap=40)
    chunk_summaries = [summarize_text(chunk, mode=mode) for chunk in chunks]
    combined = "\n".join(chunk_summaries)
    return summarize_text(combined, mode=mode, user_instruction=user_instruction)
