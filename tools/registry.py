"""Schemas and synchronous handlers for the SWE workspace."""

from dataclasses import dataclass
import json
import logging
from typing import Callable

from tools.catalog import TOOLSETS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolEntry:
    schema: dict
    handler: Callable
    max_result_size_chars: int | None


class ToolRegistry:
    def __init__(self):
        self._entries = {}

    def register(self, name, toolset, schema, handler, max_result_size_chars=None):
        if name not in TOOLSETS[toolset] or name in self._entries:
            raise ValueError(f"Invalid or duplicate SWE tool registration: {name}")
        self._entries[name] = ToolEntry(schema, handler, max_result_size_chars)

    def get_entry(self, name):
        return self._entries.get(name)

    def get_schema(self, name):
        entry = self.get_entry(name)
        return entry.schema if entry else None

    @staticmethod
    def _normalize_handler_result(name: str, result):
        """Enforce the result shapes supported by the agent tool pipeline.

        Normal tool results are strings.  The sole structured exception is the
        multimodal envelope consumed by the agent executor.  Returning every
        other value as a string error keeps logging, hooks, budgeting, and
        persistence from receiving values they cannot safely slice or size.
        """
        if isinstance(result, str):
            return result
        if (
            isinstance(result, dict)
            and result.get("_multimodal") is True
            and isinstance(result.get("content"), list)
        ):
            return result

        result_type = type(result).__name__
        logger.error(
            "Tool %s handler returned unsupported result type: %s",
            name,
            result_type,
        )
        return tool_error(
            f"Tool handler returned unsupported result type: {result_type}",
            error_type="tool_result_contract",
            tool=name,
            result_type=result_type,
        )

    def dispatch(self, name: str, args: dict, **kwargs) -> str | dict:
        """Execute a tool handler by name.

        * Handler results are normalized to a string or supported multimodal
          envelope before leaving the registry.
        * All exceptions are caught and returned as ``{"error": "..."}``
          for consistent error format.
        """
        entry = self.get_entry(name)
        if not entry:
            return tool_error(f"Unknown tool: {name}")
        try:
            if not isinstance(args, dict):
                return json.dumps({
                    "error": f"Tool {name!r} arguments must be a JSON object",
                    "tool": name,
                })

            parameters = entry.schema.get("parameters") or {}
            required = parameters.get("required") or []
            missing = [key for key in required if key not in args]
            if missing:
                return json.dumps({
                    "error": (
                        f"Missing required argument(s) for tool {name!r}: "
                        f"{', '.join(missing)}"
                    ),
                    "tool": name,
                    "tool_executed": False,
                    "missing_required_arguments": missing,
                    "retry_instruction": (
                        f"Retry {name!r} with every required argument: "
                        f"{', '.join(required)}"
                    ),
                })

            result = entry.handler(args, **kwargs)
            return self._normalize_handler_result(name, result)
        except Exception as e:
            logger.exception("Tool %s dispatch error: %s", name, e)
            # Route through the sanitizer so framing tokens / CDATA / fences
            # in exception strings don't reach the model as structural noise.
            # See model_tools._sanitize_tool_error for rationale.
            raw = f"Tool execution failed: {type(e).__name__}: {e}"
            try:
                from tools.dispatch import _sanitize_tool_error
                sanitized = _sanitize_tool_error(raw)
            except Exception:
                sanitized = raw  # defensive: never let the sanitizer block error propagation
            return tool_error(sanitized)

    # ------------------------------------------------------------------
    # Query helpers  (replace redundant dicts in model_tools.py)
    # ------------------------------------------------------------------

    def get_max_result_size(self, name: str, default: int | float | None = None) -> int | float:
        """Return per-tool max result size, or *default* (or global default)."""
        entry = self.get_entry(name)
        if entry and entry.max_result_size_chars is not None:
            return entry.max_result_size_chars
        if default is not None:
            return default
        from tools.budget_config import DEFAULT_RESULT_SIZE_CHARS
        return DEFAULT_RESULT_SIZE_CHARS


registry = ToolRegistry()


def tool_error(message, **extra) -> str:
    """Return a JSON error string for tool handlers.

    >>> tool_error("file not found")
    '{"error": "file not found"}'
    >>> tool_error("bad input", success=False)
    '{"error": "bad input", "success": false}'
    """
    result = {"error": str(message)}
    if extra:
        result.update(extra)
    return json.dumps(result, ensure_ascii=False)


def tool_result(data=None, **kwargs) -> str:
    """Return a JSON result string for tool handlers.

    Accepts a dict positional arg *or* keyword arguments (not both):

    >>> tool_result(success=True, count=42)
    '{"success": true, "count": 42}'
    >>> tool_result({"key": "value"})
    '{"key": "value"}'
    """
    if data is not None:
        return json.dumps(data, ensure_ascii=False)
    return json.dumps(kwargs, ensure_ascii=False)
