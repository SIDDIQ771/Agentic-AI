from typing import Dict, Any
import threading

_lock = threading.Lock()
_STORE: Dict[str, Dict[str, Any]] = {}


def get_session(session_id: str) -> Dict[str, Any]:
    with _lock:
        return _STORE.setdefault(session_id, {"history": [], "last_execution": None})


def update_session(session_id: str, **kwargs):
    with _lock:
        session = _STORE.setdefault(session_id, {"history": [], "last_execution": None})
        session.update(kwargs)
        return session


def append_history(session_id: str, role: str, content: str):
    with _lock:
        session = _STORE.setdefault(session_id, {"history": [], "last_execution": None})
        session["history"].append({"role": role, "content": content})
        return session
