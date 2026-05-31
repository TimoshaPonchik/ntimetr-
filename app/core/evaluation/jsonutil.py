"""Извлечение JSON из ответа LLM (вложенные объекты)."""
from __future__ import annotations

import json
import re


_JSON_OBJECT_ANY = re.compile(r"\{[\s\S]*\}")


def extract_json_object(raw: str | None) -> dict | None:
    if not raw or not isinstance(raw, str):
        return None
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = _JSON_OBJECT_ANY.search(raw)
    if not match:
        return None
    text = match.group(0)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return json.loads(text[: text.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            return None
