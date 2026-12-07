# RAG Chatbot over Real Documents

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from your own documents, returns the source chunks, and logs retrieval quality so failures can be diagnosed.

## Architecture
Documents -> chunking -> embeddings (sentence-transformers) -> FAISS index -> top-k retrieval -> LLM answer with sources -> FastAPI

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your API key and model name
# put .pdf/.txt/.md files in data/docs/
python -m app.ingest
uvicorn app.main:app --reload
```

## Usage
```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

## Docker
```bash
docker build -t rag-chatbot .
docker run -p 8000:8000 --env-file .env rag-chatbot
```
(Run `python -m app.ingest` first so `index_store/` exists, or mount it as a volume.)

## Tests
`pytest`

## Issues found and fixed (fill in with YOUR real results)
- Problem: [e.g., answers missed key facts] -> Cause: [chunk size too small] -> Fix: [increased to 500 with overlap 80] -> Result: [accuracy X% -> Y% on N test questions]

See `TROUBLESHOOTING.md` for the full diagnosis guide.
