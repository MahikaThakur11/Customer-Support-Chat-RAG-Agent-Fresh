# app.py
import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from openai import OpenAI
import numpy as np
import faiss
from utils import load_pickle
from typing import List

# ----------------- Configuration -----------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
INDEX_PATH = os.getenv("INDEX_PATH", "./data/faiss.index")
META_PATH = os.getenv("META_PATH", "./data/meta.pkl")
CHUNKS_PATH = META_PATH.replace(".pkl", ".chunks.pkl")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not set in environment variables.")

client = OpenAI(api_key=OPENAI_API_KEY)

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests

# ----------------- Load index and metadata -----------------
if not os.path.exists(INDEX_PATH):
    raise ValueError(f"Index not found at {INDEX_PATH}. Run ingest.py first.")
if not os.path.exists(META_PATH) or not os.path.exists(CHUNKS_PATH):
    raise ValueError("Metadata or chunks file missing. Run ingest.py first.")

index = faiss.read_index(INDEX_PATH)
metadata = load_pickle(META_PATH)
chunks = load_pickle(CHUNKS_PATH)

# ----------------- Helper functions -----------------
def embed_query(text: str):
    resp = client.embeddings.create(model=EMBED_MODEL, input=text)
    return np.array(resp.data[0].embedding, dtype=np.float32)

def retrieve_top_k(query: str, top_k: int = 4):
    q_emb = embed_query(query)
    D, I = index.search(np.expand_dims(q_emb, axis=0), top_k)
    results = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0:
            continue
        meta = metadata[idx]
        chunk_text = chunks[idx]
        results.append({"score": float(score), "meta": meta, "text": chunk_text})
    return results

def build_prompt(query: str, retrieved: List[dict]) -> str:
    context = "\n\n---\n\n".join(
        [f"SOURCE: {r['meta']['source']} (chunk {r['meta']['chunk_id']})\n{r['text']}" for r in retrieved]
    )
    system = (
        "You are a helpful customer support assistant. Use the provided context to answer the user's question. "
        "If the answer is not in the context, say you don't know and suggest a fallback such as 'please contact support'."
    )
    prompt = f"{system}\n\nCONTEXT:\n{context}\n\nUSER QUESTION:\n{query}\n\nANSWER:"
    return prompt

def call_llm(prompt: str, temperature: float = 0.0):
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=512
    )
    return response.choices[0].message["content"]

# ----------------- Routes -----------------
@app.route("/", methods=["GET"])
def home():
    return "Customer Support RAG Agent is running!"

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/query", methods=["POST"])
def query():
    body = request.get_json()
    if not body:
        return jsonify({"error": "Request body must be JSON"}), 400
    
    query_text = body.get("query")
    top_k = int(body.get("top_k", 4))
    
    if not query_text:
        return jsonify({"error": "Missing 'query' field"}), 400

    try:
        retrieved = retrieve_top_k(query_text, top_k)
        prompt = build_prompt(query_text, retrieved)
        answer = call_llm(prompt, temperature=0.0)
    except Exception as e:
        print("Error inside /query:", e)   # <-- Add this
        return jsonify({"error": str(e)}), 500

    return jsonify({"query": query_text, "answer": answer, "retrieved": retrieved})

'''
@app.route("/query", methods=["POST"])
def query():
    body = request.get_json()
    if not body:
        return jsonify({"error": "Request body must be JSON"}), 400
    
    query_text = body.get("query")
    top_k = int(body.get("top_k", 4))
    
    if not query_text:
        return jsonify({"error": "Missing 'query' field"}), 400

    try:
        retrieved = retrieve_top_k(query_text, top_k)
        prompt = build_prompt(query_text, retrieved)
        answer = call_llm(prompt, temperature=0.0)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"query": query_text, "answer": answer, "retrieved": retrieved})
'''
# ----------------- Main -----------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
