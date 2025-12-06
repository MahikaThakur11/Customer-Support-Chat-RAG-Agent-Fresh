## utils.py

# utils.py
import os
import re
import math
import pickle
from typing import List, Tuple
from pathlib import Path
from PyPDF2 import PdfReader

def load_text_files_from_dir(dir_path: str, ext=(".txt", ".md")) -> List[Tuple[str, str]]:
    """
    Returns list of (filename, text)
    """
    res = []
    p = Path(dir_path)
    for f in p.iterdir():
        if f.suffix.lower() in ext:
            text = f.read_text(encoding="utf-8")
            res.append((str(f.name), text))
    return res

def load_pdfs_from_dir(dir_path: str) -> List[Tuple[str, str]]:
    res = []
    p = Path(dir_path)
    for f in p.iterdir():
        if f.suffix.lower() == ".pdf":
            text = ""
            reader = PdfReader(str(f))
            for page in reader.pages:
                text += page.extract_text() or ""
            res.append((str(f.name), text))
    return res

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Chunk by characters with overlap. Simple and effective for demo.
    """
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
        if start >= len(text):
            break
    return [c for c in chunks if c]

def save_pickle(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)
