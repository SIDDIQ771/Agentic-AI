import os
import re
import logging
from typing import List, Tuple, Optional, Dict, Any

from tool_registry import Tool

logger = logging.getLogger("selector")

_client = None
_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")


def _get_client():
    global _client
    if _client is not None:
        return _client
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        _client = anthropic.Anthropic(api_key=api_key)
        return _client
    except Exception as e:
        logger.warning(f"Could not initialize Anthropic client: {e}")
        return None


def llm_available() -> bool:
    return _get_client() is not None


def select_tool_llm(query: str, candidates: List[Tuple[Tool, float]],
                     conversation_history: Optional[List[Dict[str, str]]] = None
                     ) -> Tuple[Optional[Tool], Dict[str, Any], str]:
    """Real LLM tool-calling. Returns (selected_tool, extracted_args, raw_model_text)."""
    client = _get_client()
    tool_defs = [t.anthropic_tool_def() for t, _ in candidates]
    by_name = {t.anthropic_tool_def()["name"]: t for t, _ in candidates}

    messages = list(conversation_history or [])
    messages.append({"role": "user", "content": query})

    system = (
        "You are a routing engine for a financial platform assistant. You will "
        "be given a small set of candidate tools that have already been "
        "narrowed down by semantic retrieval. Choose exactly one tool that best "
        "fulfills the user's request and call it with the correct arguments "
        "extracted from their message. If a required argument isn't mentioned "
        "by the user, omit it rather than guessing a value."
    )

    response = client.messages.create(
        model=_MODEL,
        max_tokens=1024,
        system=system,
        messages=messages,
        tools=tool_defs,
        tool_choice={"type": "any"},
    )

    text_parts = [b.text for b in response.content if b.type == "text"]
    tool_use = next((b for b in response.content if b.type == "tool_use"), None)

    if tool_use is None:
        return None, {}, " ".join(text_parts)

    selected = by_name.get(tool_use.name)
    return selected, dict(tool_use.input), " ".join(text_parts)



# Heuristic fallback (no API key configured)

def select_tool_heuristic(query: str, candidates: List[Tuple[Tool, float]]
                           ) -> Tuple[Optional[Tool], Dict[str, Any]]:
    if not candidates:
        return None, {}
    top_tool, _ = candidates[0]
    args = _extract_args_regex(query, top_tool)
    return top_tool, args


def _extract_args_regex(query: str, tool: Tool) -> Dict[str, Any]:
    args = {}
    email = re.search(r"[\w.\-]+@[\w.\-]+\.\w+", query)
    amount = re.search(r"\$\s?(\d+(?:\.\d{1,2})?)", query)
    user_id = re.search(r"user[_ ]?(\w+)", query, re.I)
    generic_id = re.search(r"\b(inv|invoice|pay|payment|dispute)[_\-]?(\w+)\b", query, re.I)
    period = "last_month" if re.search(r"last month", query, re.I) else (
             "this_month" if re.search(r"this month", query, re.I) else None)

    for p in tool.params:
        if "email" in p.name and email:
            args[p.name] = email.group(0)
        elif "amount" in p.name and amount:
            args[p.name] = float(amount.group(1))
        elif p.name == "user_id" and user_id:
            args[p.name] = f"user_{user_id.group(1)}"
        elif "id" in p.name and generic_id and p.name not in args:
            args[p.name] = generic_id.group(0)
        elif p.name == "period" and period:
            args[p.name] = period
        elif p.name == "query":
            args[p.name] = query
    return args
