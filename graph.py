import re
import logging
from typing import TypedDict, List, Dict, Any, Optional

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver

from retriever import get_shared_retriever
from selector import select_tool_llm, select_tool_heuristic, llm_available
from validation import validate_args
from tool_registry import Tool, get_tool_by_id
from session_store import get_session, update_session, append_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("graph")

TOP_K = 5
CONFIDENCE_FLOOR = 0.03 


class StepResult(TypedDict, total=False):
    query: str
    tool_id: Optional[str]
    args: Dict[str, Any]
    result: Any
    error: Optional[str]


class AgentState(TypedDict, total=False):
    session_id: str
    original_query: str
    steps: List[str]
    step_index: int
    step_results: List[StepResult]

    # per-step working fields
    query: str
    trace: List[str]
    domains: List[str]
    candidates: List[Any] 
    selected_tool_id: Optional[str]
    args: Dict[str, Any]
    validation_errors: List[str]
    needs_confirmation: bool
    confirmed: bool
    clarification_needed: bool
    result: Optional[Any]


def log(state: AgentState, msg: str):
    state.setdefault("trace", []).append(msg)
    logger.info(msg)


_SPLIT_THEN = re.compile(r"\s*,?\s*\b(?:and then|then)\b\s*", re.I)
_SPLIT_AND = re.compile(r"\s+\band\b\s+", re.I)


def plan_node(state: AgentState) -> AgentState:
    query = state["original_query"]
    parts = [p.strip() for p in _SPLIT_THEN.split(query) if p.strip()]
    if len(parts) < 2:
        candidate = [p.strip() for p in _SPLIT_AND.split(query) if p.strip()]
        if len(candidate) == 2 and all(len(p.split()) >= 3 for p in candidate):
            parts = candidate

    steps = parts if len(parts) >= 2 else [query]
    state["steps"] = steps
    state["step_index"] = 0
    state["step_results"] = []
    state["query"] = steps[0]
    state["trace"] = []
    log(state, f"[Planner] decomposed into {len(steps)} step(s): {steps}")
    return state


# Supervisor — coarse domain routing

def supervisor_node(state: AgentState) -> AgentState:
    retriever = get_shared_retriever()
    ranked = retriever.classify_domain(state["query"], top_n=2)
    domains = [d for d, score in ranked if score > 0] or [d for d, _ in ranked]
    state["domains"] = domains
    log(state, f"[Supervisor] step={state['step_index']+1}/{len(state['steps'])} "
               f"domains: {[(d, round(s, 3)) for d, s in ranked]} -> {domains}")
    return state


# Retriever — narrows full registry to top-k within domain(s)

def retriever_node(state: AgentState) -> AgentState:
    retriever = get_shared_retriever()
    total = len(retriever.tools)
    results = retriever.retrieve(state["query"], k=TOP_K, domains=state["domains"])
    # store only plain (id, score) pairs — Tool objects aren't checkpoint-serializable
    state["candidates"] = [[t.id, s] for t, s in results]
    log(state, f"[Retriever] backend={retriever.backend_name} narrowed {total} -> "
               f"{len(results)}: " + ", ".join(f"{t.name}({s:.3f})" for t, s in results))
    return state


# Selector — REAL Anthropic tool-calling (or heuristic fallback, disclosed)

def selector_node(state: AgentState) -> AgentState:
    candidates_raw = state["candidates"]
    if not candidates_raw or candidates_raw[0][1] < CONFIDENCE_FLOOR:
        state["clarification_needed"] = True
        log(state, "[Selector] no confident candidate -> clarification needed")
        return state

    candidates = [(get_tool_by_id(tid), score) for tid, score in candidates_raw]

    if llm_available():
        tool, args, model_text = select_tool_llm(state["query"], candidates)
        mode = "LLM (Anthropic tool-calling)"
    else:
        tool, args = select_tool_heuristic(state["query"], candidates)
        model_text = ""
        mode = "heuristic fallback (no ANTHROPIC_API_KEY set)"

    if tool is None:
        state["clarification_needed"] = True
        log(state, f"[Selector:{mode}] model declined to call a tool"
                   + (f" — said: {model_text}" if model_text else ""))
        return state

    state["selected_tool_id"] = tool.id
    state["args"] = args
    state["needs_confirmation"] = tool.risk in ("write", "destructive")
    log(state, f"[Selector:{mode}] selected {tool.id} args={args}")
    return state


# Validator — real Pydantic schema validation

def validator_node(state: AgentState) -> AgentState:
    tool = get_tool_by_id(state["selected_tool_id"])
    valid, cleaned, errors = validate_args(tool, state["args"])
    state["args"] = cleaned
    state["validation_errors"] = errors
    if not valid:
        log(state, f"[Validator] INVALID args for {tool.id}: {errors}")
    else:
        log(state, f"[Validator] args OK for {tool.id}")
    return state


# Confirmation — REAL LangGraph interrupt, not a print statement

def confirmation_node(state: AgentState) -> AgentState:
    tool = get_tool_by_id(state["selected_tool_id"])
    decision = interrupt({
        "type": "confirmation_required",
        "tool": tool.id,
        "risk": tool.risk,
        "args": state["args"],
        "message": f"About to run '{tool.id}' (risk tier: {tool.risk}) with "
                    f"args {state['args']}. Confirm?",
    })
    confirmed = str(decision).strip().lower() in ("yes", "y", "true", "confirm", "confirmed")
    state["confirmed"] = confirmed
    log(state, f"[Confirm] user response={decision!r} -> confirmed={confirmed}")
    return state


# Executor

def executor_node(state: AgentState) -> AgentState:
    tool = get_tool_by_id(state["selected_tool_id"])

    if state["validation_errors"]:
        result = {"status": "error", "reason": "validation_failed",
                  "errors": state["validation_errors"]}
    elif state.get("needs_confirmation") and not state.get("confirmed", False):
        result = {"status": "cancelled", "reason": "user_did_not_confirm"}
    else:
        args = dict(state["args"])
        args["_session_id"] = state["session_id"]
        try:
            result = tool.executor(args)
        except Exception as e:
            logger.exception(f"Tool execution failed: {tool.id}")
            result = {"status": "error", "reason": "execution_exception", "detail": str(e)}

    state["result"] = result
    update_session(state["session_id"], last_execution={"tool": tool.id, "result": result})
    log(state, f"[Executor] {result}")
    return state


def clarify_node(state: AgentState) -> AgentState:
    state["result"] = {"status": "clarification_needed",
                        "message": "Could you rephrase or provide more detail?"}
    log(state, "[Clarify] asked user for more detail")
    return state


# Step advance / loop control for multi-step plans

def advance_node(state: AgentState) -> AgentState:
    state["step_results"].append({
        "query": state["query"],
        "tool_id": state.get("selected_tool_id"),
        "args": state.get("args", {}),
        "result": state.get("result"),
    })
    state["step_index"] += 1
    if state["step_index"] < len(state["steps"]):
        state["query"] = state["steps"][state["step_index"]]
        # reset per-step fields
        for k in ("candidates", "selected_tool_id", "args", "validation_errors",
                   "needs_confirmation", "confirmed", "clarification_needed", "result"):
            state[k] = [] if k == "candidates" else (
                {} if k in ("args",) else (False if "confirm" in k or "clarification" in k else None))
    return state


def has_more_steps(state: AgentState) -> str:
    return "next_step" if state["step_index"] < len(state["steps"]) else "done"


def route_after_selector(state: AgentState) -> str:
    if state.get("clarification_needed"):
        return "clarify"
    return "validate"


def route_after_validator(state: AgentState) -> str:
    if state["validation_errors"]:
        return "execute"  # executor reports the validation failure as the result
    if state.get("needs_confirmation"):
        return "confirm"
    return "execute"


# Build

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("plan", plan_node)
    g.add_node("supervisor", supervisor_node)
    g.add_node("retrieve", retriever_node)
    g.add_node("select", selector_node)
    g.add_node("validate", validator_node)
    g.add_node("confirm", confirmation_node)
    g.add_node("execute", executor_node)
    g.add_node("clarify", clarify_node)
    g.add_node("advance", advance_node)

    g.set_entry_point("plan")
    g.add_edge("plan", "supervisor")
    g.add_edge("supervisor", "retrieve")
    g.add_edge("retrieve", "select")
    g.add_conditional_edges("select", route_after_selector,
                             {"clarify": "clarify", "validate": "validate"})
    g.add_conditional_edges("validate", route_after_validator,
                             {"confirm": "confirm", "execute": "execute"})
    g.add_edge("confirm", "execute")
    g.add_edge("execute", "advance")
    g.add_edge("clarify", "advance")
    g.add_conditional_edges("advance", has_more_steps,
                             {"next_step": "supervisor", "done": END})

    return g.compile(checkpointer=MemorySaver())


def run_query(query: str, session_id: str, graph):
    """First call for a given session/query. May pause on a confirmation
    interrupt — check the return value for `__interrupt__`."""
    config = {"configurable": {"thread_id": session_id}}
    initial: AgentState = {
        "session_id": session_id, "original_query": query,
        "steps": [], "step_index": 0, "step_results": [],
    }
    append_history(session_id, "user", query)
    return graph.invoke(initial, config=config)


def resume_confirmation(decision: str, session_id: str, graph):
    """Second call, after a human answers a confirmation interrupt."""
    config = {"configurable": {"thread_id": session_id}}
    return graph.invoke(Command(resume=decision), config=config)
