"""Parse and render the XML and OpenAI tool messages used by SWE episodes."""

import ast
import json
import re
from typing import Any, Dict, List, Optional

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)

_QWEN_FUNCTION_RE = re.compile(
    r"<\s*function\s*=\s*([^>\s]+)\s*>\s*(.*?)\s*<\s*/\s*function\s*>",
    re.DOTALL | re.IGNORECASE,
)

_QWEN_PARAMETER_RE = re.compile(
    r"<\s*parameter\s*=\s*([^>\s]+)\s*>(.*?)<\s*/\s*parameter\s*>",
    re.DOTALL | re.IGNORECASE,
)

def _jsonish_loads(value: str) -> Any:
    """Parse JSON, falling back to Python literal syntax for older prompts."""
    text = (value or "").strip()
    if not text:
        raise ValueError("empty tool_call block")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)

def _safe_json_loads(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped.startswith(("{", "[")):
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value

def _parse_qwen_xml_tool_calls(block: str, *, id_prefix: str = "tool") -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for match in _QWEN_FUNCTION_RE.finditer(block or ""):
        name = str(match.group(1) or "").strip()
        body = match.group(2) or ""
        arguments: Dict[str, Any] = {}
        for param_match in _QWEN_PARAMETER_RE.finditer(body):
            key = str(param_match.group(1) or "").strip()
            if not key:
                continue
            raw_value = (param_match.group(2) or "").strip()
            arguments[key] = _safe_json_loads(raw_value)
        calls.append({
            "id": f"{id_prefix}_{len(calls)}",
            "name": name or "__invalid_tool_call__",
            "arguments": arguments,
            "raw": match.group(0).strip(),
        })
    return calls

def _parse_tool_calls(content: str) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    blocks = _TOOL_CALL_RE.findall(content or "")
    for index, block in enumerate(blocks):
        qwen_calls = _parse_qwen_xml_tool_calls(block, id_prefix=f"tool_{index}")
        if qwen_calls:
            calls.extend(qwen_calls)
            continue

        try:
            parsed = _jsonish_loads(block)
        except Exception as exc:
            calls.append({
                "id": f"tool_{index}",
                "name": "__invalid_tool_call__",
                "arguments": {},
                "parse_error": str(exc),
                "raw": block.strip(),
            })
            continue

        if isinstance(parsed, list):
            iterable = parsed
        else:
            iterable = [parsed]
        for item in iterable:
            if not isinstance(item, dict):
                calls.append({
                    "id": f"tool_{index}",
                    "name": "__invalid_tool_call__",
                    "arguments": {},
                    "parse_error": "tool_call block did not contain an object",
                    "raw": block.strip(),
                })
                continue
            name = str(item.get("name") or item.get("function") or "").strip()
            arguments = item.get("arguments") or item.get("args") or {}
            if isinstance(arguments, str):
                try:
                    arguments = _jsonish_loads(arguments)
                except Exception:
                    arguments = {"raw": arguments}
            if not isinstance(arguments, dict):
                arguments = {"value": arguments}
            calls.append({
                "id": str(item.get("id") or f"tool_{len(calls)}"),
                "name": name or "__invalid_tool_call__",
                "arguments": arguments,
                "raw": block.strip(),
            })

    if not calls and not blocks:
        calls.extend(_parse_qwen_xml_tool_calls(content or ""))
    return calls

def _tool_response_xml(tool_call_id: str, name: str, content: Any) -> str:
    return "<tool_response>\n" + json.dumps({
        "tool_call_id": tool_call_id,
        "name": name,
        "content": content,
    }, ensure_ascii=False) + "\n</tool_response>"

def _tool_call_xml(name: str, arguments: Dict[str, Any]) -> str:
    parameter_lines: List[str] = []
    for key, value in (arguments or {}).items():
        if isinstance(value, str):
            text_value = value
        else:
            text_value = json.dumps(value, ensure_ascii=False)
        parameter_lines.append(f"<parameter={key}>{text_value}</parameter>")
    parameters = "\n".join(parameter_lines)
    if parameters:
        parameters = f"\n{parameters}\n"
    return f"<tool_call>\n<function={name}>{parameters}</function>\n</tool_call>"

def _normalize_openai_tool_calls(message_tool_calls: Any) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for index, raw_call in enumerate(message_tool_calls or []):
        function = getattr(raw_call, "function", None)
        if function is None and isinstance(raw_call, dict):
            function = raw_call.get("function") or {}

        tool_call_id = getattr(raw_call, "id", None)
        if tool_call_id is None and isinstance(raw_call, dict):
            tool_call_id = raw_call.get("id")
        tool_call_id = str(tool_call_id or f"tool_{index}")

        name = getattr(function, "name", None)
        if name is None and isinstance(function, dict):
            name = function.get("name")
        if name is None and isinstance(raw_call, dict):
            name = raw_call.get("name")

        raw_arguments = getattr(function, "arguments", None)
        if raw_arguments is None and isinstance(function, dict):
            raw_arguments = function.get("arguments")
        if raw_arguments is None and isinstance(raw_call, dict):
            raw_arguments = raw_call.get("arguments") or raw_call.get("args") or {}

        parsed_arguments: Dict[str, Any]
        parse_error: Optional[str] = None
        if isinstance(raw_arguments, str):
            try:
                parsed = _jsonish_loads(raw_arguments)
                parsed_arguments = parsed if isinstance(parsed, dict) else {"value": parsed}
            except Exception as exc:
                parsed_arguments = {}
                parse_error = str(exc)
        elif isinstance(raw_arguments, dict):
            parsed_arguments = raw_arguments
        elif raw_arguments is None:
            parsed_arguments = {}
        else:
            parsed_arguments = {"value": raw_arguments}

        call = {
            "id": tool_call_id,
            "name": str(name or "__invalid_tool_call__").strip() or "__invalid_tool_call__",
            "arguments": parsed_arguments,
            "raw": raw_arguments if isinstance(raw_arguments, str) else json.dumps(raw_arguments, ensure_ascii=False),
        }
        if parse_error is not None:
            call["name"] = "__invalid_tool_call__"
            call["parse_error"] = parse_error
        calls.append(call)
    return calls

def _serialize_openai_tool_calls(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "id": call["id"],
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
            },
        }
        for call in tool_calls
    ]
