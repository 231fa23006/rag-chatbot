# Troubleshooting Guide

| Symptom | Likely cause | How to diagnose | Fix |
|---|---|---|---|
| "I could not find this in the documents" for a valid question | Chunks too small/large, or score threshold too high | Check `top_score` in logs | Tune `chunk_size`, `overlap`, `MIN_SCORE` |
| Answer mixes unrelated facts | Too many loosely related chunks retrieved | Print retrieved chunks | Lower `k`, increase `MIN_SCORE` |
| Hallucinated answer | Prompt not restricting to context | Compare answer with sources | Keep "ONLY the context" instruction, return sources |
| 503 "Index missing" | Ingestion not run | Check `index_store/` exists | `python -m app.ingest` |
| Warning "No text extracted" | Scanned PDF with no text layer | Open the PDF and try selecting text | Run OCR first |
| 500 error from `/ask` | Missing or invalid API key/model | Read the API logs | Fix `.env` values |
