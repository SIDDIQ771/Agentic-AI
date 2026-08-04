"""
Run: uvicorn main:app --reload --port 8000

Endpoints:
  POST /chat            { "session_id": str, "message": str }
  POST /chat/confirm     { "session_id": str, "decision": "yes"|"no" }
  GET  /health
  GET  /tools            list the registry (debugging / ops visibility)
"""

import logging

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Any, Dict

from graph import build_graph
from retriever import get_shared_retriever
from selector import llm_available

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

app = FastAPI(title="Datazoic Agentic System — Production MVP", version="0.2.0")
_graph = build_graph()  # single compiled graph instance, shared checkpointer across sessions


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ConfirmRequest(BaseModel):
    session_id: str
    decision: str 


class ChatResponse(BaseModel):
    session_id: str
    status: str 
    trace: list
    step_results: Optional[list] = None
    confirmation: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


def _format_response(session_id: str, result: dict) -> ChatResponse:
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        return ChatResponse(session_id=session_id, status="needs_confirmation",
                             trace=[], confirmation=payload)
    return ChatResponse(session_id=session_id, status="completed",
                         trace=result.get("trace", []),
                         step_results=result.get("step_results", []))


@app.get("/health")
def health():
    retriever = get_shared_retriever()
    return {
        "status": "ok",
        "tool_count": len(retriever.tools),
        "retrieval_backend": retriever.backend_name,
        "llm_selector_active": llm_available(),
    }


@app.get("/tools")
def list_tools():
    retriever = get_shared_retriever()
    return {
        "count": len(retriever.tools),
        "domains": retriever.domains,
        "tools": [{"id": t.id, "domain": t.domain, "risk": t.risk,
                   "description": t.description} for t in retriever.tools],
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")
    try:
        config = {"configurable": {"thread_id": req.session_id}}
        result = _graph.invoke(
            {"session_id": req.session_id, "original_query": req.message,
             "steps": [], "step_index": 0, "step_results": []},
            config=config,
        )
        return _format_response(req.session_id, result)
    except Exception as e:
        logger.exception("chat failed")
        return ChatResponse(session_id=req.session_id, status="error",
                             trace=[], error=str(e))


@app.post("/chat/confirm", response_model=ChatResponse)
def confirm(req: ConfirmRequest):
    from langgraph.types import Command
    try:
        config = {"configurable": {"thread_id": req.session_id}}
        result = _graph.invoke(Command(resume=req.decision), config=config)
        return _format_response(req.session_id, result)
    except Exception as e:
        logger.exception("confirm failed")
        return ChatResponse(session_id=req.session_id, status="error",
                             trace=[], error=str(e))
