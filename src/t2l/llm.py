"""Tiny OpenAI-compatible chat client (stdlib only) with structured-output fallbacks."""

from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def post_json(url: str, payload: dict, headers: dict | None = None, timeout: float = 300) -> dict:
    """POST JSON and return the decoded reply. `timeout` bounds the whole request, not just each read:
    OpenRouter keeps slow requests alive by sending whitespace, which would reset a per-read timeout forever."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    deadline = time.monotonic() + timeout
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            chunks = []
            while chunk := r.read1(65536):
                chunks.append(chunk)
                if time.monotonic() > deadline:
                    raise TimeoutError
            return json.loads(b"".join(chunks).decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        try:
            j = json.loads(detail)
            err = j.get("error", j)
            detail = err.get("message", detail) if isinstance(err, dict) else str(err)
            meta = err.get("metadata", {}) if isinstance(err, dict) else {}
            if isinstance(meta, dict) and meta.get("raw"):
                detail += f" ({str(meta['raw'])[:300]})"
        except ValueError:
            pass
        raise LLMError(f"HTTP {e.code}: {detail[:800]}", status=e.code) from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):
            raise LLMError(f"No reply within {timeout:.0f}s", status=408) from None
        raise LLMError(f"Cannot reach {url}: {e.reason}") from None
    except TimeoutError:
        raise LLMError(f"No reply within {timeout:.0f}s", status=408) from None
    except (OSError, ValueError, http.client.HTTPException) as e:  # connection lost midway, or not JSON
        raise LLMError(f"Bad reply from {url}: {type(e).__name__}: {e}") from None


def get_json(url: str, headers: dict | None = None, timeout: float = 30) -> dict:
    req = urllib.request.Request(url)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_json_content(content: str) -> dict:
    content = content.strip()
    content = re.sub(r"^<think>.*?</think>", "", content, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", content, re.S)
    if fence:
        content = fence.group(1)
    try:
        return json.loads(content)
    except ValueError:
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(content[start : end + 1])
            except ValueError:
                pass
    raise LLMError("Model did not return valid JSON. Raw reply starts with: " + content[:300])


def chat_json(
    base_url: str,
    model: str,
    messages: list[dict],
    schema: dict,
    *,
    api_key: str = "",
    extra: dict | None = None,
    headers: dict | None = None,
    timeout: float = 300,
    grammar: str | None = None,
) -> tuple[dict, dict]:
    """Ask for JSON matching `schema`. Returns (parsed, raw_response).

    Tries a llama.cpp GBNF `grammar` first when given, then strict json_schema, then json_object, then plain
    prompting.
    """
    hdrs = dict(headers or {})
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    url = base_url.rstrip("/") + "/chat/completions"
    base = {"model": model, "messages": messages, "temperature": 0, **(extra or {})}

    modes: list[dict | None] = [{"grammar": grammar}] if grammar else []
    modes += [
        {"response_format": {"type": "json_schema", "json_schema": {"name": "order", "strict": True, "schema": schema}}},
        {"response_format": {"type": "json_object"}},
        None,
    ]
    last_err: LLMError | None = None
    for mode in modes:
        payload = dict(base)
        if mode:
            payload.update(mode)
        try:
            resp = post_json(url, payload, hdrs, timeout=timeout)
        except LLMError as e:
            # Only fall back when the server rejects the response_format; otherwise surface it.
            if e.status in (400, 422) and mode is not None and _is_format_error(str(e)):
                last_err = e
                continue
            raise
        if "error" in resp:
            raise LLMError(str(resp["error"])[:800])
        try:
            msg = resp["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"Unexpected response: {str(resp)[:500]}") from None
        content = msg.get("content") or ""
        if not content.strip() and msg.get("reasoning_content"):
            content = msg["reasoning_content"]
        try:
            return parse_json_content(content), resp
        except LLMError as e:
            last_err = e
            if mode is None:
                raise
            continue
    raise last_err or LLMError("No response")


def _is_format_error(msg: str) -> bool:
    m = msg.lower()
    return any(k in m for k in ("response_format", "json_schema", "schema", "grammar", "structured", "json mode", "not support"))
