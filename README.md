# RAG Customer Support Agent

Small RAG demo that:
- Ingests text or PDF files, chunks and creates embeddings
- Stores embeddings in a FAISS index with metadata
- Serves a simple Flask endpoint to query the agent (retrieval + generation)
- Has a basic evaluation script

## Quick setup (local demo)

1. Clone repo:
   ```bash
   git clone <repo-url>
   cd rag-support-agent
