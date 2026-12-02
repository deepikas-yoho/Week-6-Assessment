# Week 6 Weekly Assessment - Semantic Document Search

## Setup
```
python -m venv venv && venv\Scripts\activate      # Windows
pip install -r requirements.txt
copy .env.example .env                            # fill OPENAI_API_KEY and API_KEY
docker run -p 6333:6333 qdrant/qdrant             # or QDRANT_URL=local in .env
```
Put 5+ PDF/DOCX/TXT files in `data/docs/`, fill `data/chunk_questions.json` (10) and `data/eval_queries.json` (15).

## Run
| Task | Command |
|------|---------|
| 1 | `python task1_embeddings.py` |
| 2 | `python task2_chunking.py` |
| 3 | `python task3_vectors.py` |
| 4 | `uvicorn app.main:app --reload`, `python task4_eval.py`, `pytest -v` |

## API
```
curl -X POST localhost:8000/search -H "X-API-Key: change-me" -H "Content-Type: application/json" \
  -d '{"query":"annual leave","top_k":3,"doc_type":"PDF","min_score":0.3}'
curl -X POST localhost:8000/documents -H "X-API-Key: change-me" -F "file=@policy.pdf"
```

## Decisions
- Qdrant (Cosine, payload indexes on doc_type/source/page): filters run inside HNSW traversal.
- Chunk sizes are measured in tokens; MiniLM truncates at ~256 tokens, so 512+ chunks lose their tail.
- Stable id = uuid5(source | page | sha256(text)); re-indexing is idempotent and an edit replaces only touched chunks.
- Evaluation compares configs in memory with a (source, page) hit rule; results saved to eval_results.json.

## Results (fill in after running)
Task 2 chunk-size table, Task 3 timings, Task 4 config comparison.
