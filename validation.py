from typing import Dict, Any, Tuple, Optional, List
from pydantic import create_model, ValidationError, EmailStr

from tool_registry import Tool

_TYPE_MAP = {"string": str, "number": float, "integer": int, "boolean": bool}


def _field_type(param):
    if param.format == "email":
        return EmailStr
    return _TYPE_MAP.get(param.type, str)


def build_model_for_tool(tool: Tool):
    fields = {}
    for p in tool.params:
        py_type = _field_type(p)
        default = ... if p.required else None
        fields[p.name] = (py_type if p.required else Optional[py_type], default)
    return create_model(f"{tool.id.replace('.', '_')}_Args", **fields)


def validate_args(tool: Tool, args: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], List[str]]:
    """Returns (is_valid, cleaned_args, error_messages)."""
    model_cls = build_model_for_tool(tool)

    filtered = {p.name: args.get(p.name) for p in tool.params if args.get(p.name) is not None}
    try:
        validated = model_cls(**filtered)
        return True, validated.model_dump(), []
    except ValidationError as e:
        errors = [f"{err['loc'][0]}: {err['msg']}" for err in e.errors()]
        return False, filtered, errors
