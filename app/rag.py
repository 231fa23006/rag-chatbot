"""Retrieve relevant chunks and ask the LLM to answer using only that context."""
import json
import os
import pathlib
import faiss
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer
from app.logger import get_logger

log = get_logger("rag")
STORE_DIR = pathlib.Path("index_store")
EMBED_MODEL = "all-MiniLM-L6-v2"
MIN_SCORE = 0.30  # below this, treat retrieval as "not relevant"

class RAG:
    def __init__(self):
        self.model = SentenceTransformer(EMBED_MODEL)
        self.index = faiss.read_index(str(STORE_DIR / "faiss.index"))
        self.chunks = json.loads((STORE_DIR / "chunks.json").read_text())
        self.client = Anthropic()  # reads ANTHROPIC_API_KEY

    def retrieve(self, question: str, k: int = 4):
        vec = self.model.encode([question], normalize_embeddings=True)
        scores, ids = self.index.search(vec, k)
        results = [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]
        log.info("Query=%r top_score=%.3f", question, results[0][1] if results else -1)
        return [(c, s) for c, s in results if s >= MIN_SCORE]

    def answer(self, question: str) -> dict:
        hits = self.retrieve(question)
        if not hits:
            log.warning("Empty retrieval for query=%r", question)
            return {"answer": "I could not find this in the documents.", "sources": []}

        context = "\n\n".join(f"[{c['source']}#{c['chunk_id']}] {c['text']}" for c, _ in hits)
        prompt = (f"Answer using ONLY the context below. If the answer is not "
                  f"in the context, say you don't know.\n\nContext:\n{context}\n\n"
                  f"Question: {question}")
        resp = self.client.messages.create(
            model=os.environ["LLM_MODEL"], max_tokens=500,
            messages=[{"role": "user", "content": prompt}])
        return {"answer": resp.content[0].text,
                "sources": sorted({f"{c['source']}#{c['chunk_id']}" for c, _ in hits})}
