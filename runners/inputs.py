"""Prompt and multimodal input helpers used by the OpenFrogNano runners."""

import base64
import mimetypes
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


VISIBLE_REASONING_PROMPT = """Agent mode:
- Keep the factual and task-focused: current state, plan, evidence from tool results, and why the next action is useful.
- Do not include private credentials, API keys, or irrelevant hidden policy text in the scratchpad.
- After the task is complete, give a short final answer with changed files and the verification command/result."""


def _api_key_from_env(base_url: str) -> Optional[str]:
    lowered = (base_url or "").lower()
    if "openai.com" in lowered:
        return os.getenv("OPENAI_API_KEY")
    if "openrouter.ai" in lowered:
        return os.getenv("OPENROUTER_API_KEY")
    return os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")


def _merge_prompts(primary: str, extra: Optional[str]) -> str:
    if extra and extra.strip():
        return primary.rstrip() + "\n\n" + extra.strip()
    return primary


_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})


_IMAGE_PART_TYPES = frozenset({"image_url", "input_image"})


def _detect_local_image_mime_type(image_path: Path) -> str:
    guessed_mime_type, _ = mimetypes.guess_type(image_path.name)
    if guessed_mime_type and guessed_mime_type.startswith("image/"):
        return guessed_mime_type

    with image_path.open("rb") as f:
        header = f.read(64)

    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    if header.startswith(b"BM"):
        return "image/bmp"

    raise ValueError(f"Unsupported local image type for multimodal prompt: {image_path}")


def _local_image_path_to_data_url(image_path: str) -> str:
    candidate = str(image_path or "").strip()
    if candidate.startswith("file://"):
        candidate = candidate[7:]

    resolved_path = Path(os.path.expanduser(candidate))
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Multimodal image path not found: {resolved_path}")

    mime_type = _detect_local_image_mime_type(resolved_path)
    encoded = base64.b64encode(resolved_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _materialize_multimodal_content(content: Any) -> Any:
    if isinstance(content, str) or not isinstance(content, list):
        return content

    normalized_parts: List[Dict[str, Any]] = []
    has_image_part = False

    for part in content:
        if isinstance(part, str):
            if part:
                normalized_parts.append({"type": "text", "text": part})
            continue

        if not isinstance(part, dict):
            continue

        part_type = str(part.get("type") or "").strip().lower()
        if part_type in _TEXT_PART_TYPES:
            text = part.get("text")
            if text is None:
                continue
            normalized_parts.append({"type": "text", "text": str(text)})
            continue

        if part_type in _IMAGE_PART_TYPES:
            image_payload = part.get("image_url")
            image_url = ""
            detail = None
            if isinstance(image_payload, dict):
                image_url = str(image_payload.get("url") or "")
                detail = image_payload.get("detail")
            elif isinstance(image_payload, str):
                image_url = image_payload
            elif isinstance(part.get("url"), str):
                image_url = str(part.get("url") or "")
                detail = part.get("detail")

            materialized_url = image_url
            if image_url and not image_url.startswith(("http://", "https://", "data:")):
                materialized_url = _local_image_path_to_data_url(image_url)

            normalized_part: Dict[str, Any] = {
                "type": "image_url",
                "image_url": {"url": materialized_url},
            }
            if detail:
                normalized_part["image_url"]["detail"] = detail
            normalized_parts.append(normalized_part)
            has_image_part = True

    if not has_image_part:
        text_parts = [part["text"] for part in normalized_parts if part.get("type") == "text" and part.get("text")]
        return "\n".join(text_parts)

    return normalized_parts


def _build_user_message(prompt_data: Dict[str, Any], prompt: str) -> Any:
    explicit_content = prompt_data.get("user_content")
    if explicit_content is None:
        explicit_content = prompt_data.get("user_message")
    if explicit_content is not None:
        return _materialize_multimodal_content(explicit_content)

    image_path = prompt_data.get("image_path")
    if image_path:
        return [
            {
                "type": "image_url",
                "image_url": {"url": _local_image_path_to_data_url(str(image_path))},
            },
            {"type": "text", "text": prompt},
        ]

    return prompt
