from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.logger import get_logger

load_dotenv()
log = get_logger("api")
app = FastAPI(title="RAG Chatbot")
_rag = None

class Question(BaseModel):
    question: str

def get_rag():
    global _rag
    if _rag is None:
        from app.rag import RAG
        _rag = RAG()
    return _rag

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(q: Question):
    if not q.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        return get_rag().answer(q.question)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Index missing. Run: python -m app.ingest")
    except Exception as e:
        log.exception("Unhandled error")
        raise HTTPException(status_code=500, detail=str(e))
