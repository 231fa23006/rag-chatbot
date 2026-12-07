from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_empty_question_rejected():
    assert client.post("/ask", json={"question": "  "}).status_code == 400
