# ingest.py
import os
import argparse
import time
from pathlib import Path
from openai import OpenAI
import numpy as np
import faiss
from tqdm import tqdm
from utils import (
    load_text_files_from_dir,
    load_pdfs_from_dir,
    chunk_text,
    save_pickle,
)

# Configure from env
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

client = OpenAI(api_key=OPENAI_API_KEY)

def get_embedding(text: str):
    # using OpenAI client: embeddings
    # returns numpy array
    resp = client.embeddings.create(model=EMBED_MODEL, input=text)
    emb = np.array(resp.data[0].embedding, dtype=np.float32)
    return emb

def build_index(embeddings, dim):
    index = faiss.IndexFlatL2(dim)
    index.add(np.vstack(embeddings))
    return index

def ingest_folder(data_dir: str, index_path: str, meta_path: str, chunk_size: int = 1000, overlap: int = 200):
    docs = []
    docs += load_text_files_from_dir(data_dir)
    docs += load_pdfs_from_dir(data_dir)
    all_chunks = []
    metadata = []
    embeddings = []
    print(f"Found {len(docs)} documents. Starting chunking & embedding.")
    for fname, text in docs:
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for i, c in enumerate(chunks):
            meta = {"source": fname, "chunk_id": i, "text_preview": c[:200]}
            metadata.append(meta)
            all_chunks.append(c)
    print(f"Total chunks: {len(all_chunks)}. Creating embeddings (this may take a while).")
    for chunk in tqdm(all_chunks):
        try:
            emb = get_embedding(chunk)
            embeddings.append(emb)
        except Exception as e:
            print("Embedding error:", e)
            # for robustness, append zero vector (rare)
            embeddings.append(np.zeros(1536, dtype=np.float32))

    dim = embeddings[0].shape[0]
    index = build_index(embeddings, dim)
    # persist index and metadata
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    save_pickle(metadata, meta_path)
    # Save raw chunks too (for retrieval)
    save_pickle(all_chunks, meta_path.replace(".pkl", ".chunks.pkl"))
    print(f"Saved index -> {index_path} and metadata -> {meta_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="folder with .txt/.md/.pdf docs")
    parser.add_argument("--index_path", default="./data/faiss.index")
    parser.add_argument("--meta_path", default="./data/meta.pkl")
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()
    ingest_folder(args.data_dir, args.index_path, args.meta_path, args.chunk_size, args.overlap)
