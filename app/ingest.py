"""Load documents, split into chunks, embed, and store a FAISS index."""
import json
import pathlib
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.logger import get_logger

log = get_logger("ingest")
DOCS_DIR = pathlib.Path("data/docs")
STORE_DIR = pathlib.Path("index_store")
EMBED_MODEL = "all-MiniLM-L6-v2"

def read_file(path: pathlib.Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")

def build_index(chunk_size: int = 500, overlap: int = 80) -> int:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = []
    for path in DOCS_DIR.glob("*"):
        if path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        text = read_file(path)
        if not text.strip():
            log.warning("No text extracted from %s (scanned PDF?)", path.name)
            continue
        for i, piece in enumerate(splitter.split_text(text)):
            chunks.append({"source": path.name, "chunk_id": i, "text": piece})

    if not chunks:
        raise RuntimeError("No documents found in data/docs. Add .txt/.md/.pdf files.")

    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    STORE_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(STORE_DIR / "faiss.index"))
    (STORE_DIR / "chunks.json").write_text(json.dumps(chunks))
    log.info("Indexed %d chunks from %s", len(chunks), DOCS_DIR)
    return len(chunks)

if __name__ == "__main__":
    build_index()
