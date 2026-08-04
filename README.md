# Production Scaling

This implementation demonstrates the architecture using an in-memory tool index. For production deployments supporting tens of thousands of tools:

Replace in-memory embeddings with FAISS/Qdrant/pgvector.
Use Approximate Nearest Neighbor (HNSW/IVF) retrieval.
Replace the in-memory session store with Redis.
Add distributed tracing and metrics.
Support dynamic tool registration and versioning.


## Run it

```bash
pip install -r requirements.txt
python3 demo.py          
pytest -v             
uvicorn main:app --reload --port 8000 
```

### Enabling the real LLM

```bash
cp .env .env
python3 demo.py
```

### Enabling real embeddings (instead of TF-IDF)

```bash
pip install sentence-transformers
python3 demo.py
```

## Try the API directly

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "u1", "message": "Send an invoice for $50 to john@example.com"}'
# -> {"status": "needs_confirmation", "confirmation": {...}}

curl -X POST localhost:8000/chat/confirm -H "Content-Type: application/json" \
  -d '{"session_id": "u1", "decision": "yes"}'
# -> {"status": "completed", "step_results": [...]}
```

## Files

- `tool_registry.py` — 30 mock tools, typed JSON-schema params, risk tiers.
- `retriever.py` — pluggable embedding backend (TF-IDF / sentence-transformers).
- `selector.py` — real Anthropic tool-calling + heuristic fallback.
- `validation.py` — dynamic Pydantic models per tool.
- `graph.py` — LangGraph state machine: plan → supervisor → retrieve →
  select → validate → confirm (real interrupt) → execute → advance/loop.
- `rag_tool.py`, `system_search_tool.py` — the two required tools.
- `session_store.py` — session state (swap for Redis/DB in real prod).
- `main.py` — FastAPI service.
- `demo.py` — offline CLI walkthrough, including the real interrupt flow
  and a multi-step composite request.
- `test_agent.py` — 16 pytest tests.
