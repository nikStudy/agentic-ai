"""Small optional Groq, Tavily, and LangSmith adapters for the workshop."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv:
    load_dotenv()


def _key(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not configured")
    return value


def _post(url: str, payload: dict[str, Any], *, headers: dict[str, str]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def groq_chat(messages: list[dict[str, str]], *, model: str = "llama-3.3-70b-versatile") -> str:
    result = _post(
        "https://api.groq.com/openai/v1/chat/completions",
        {"model": model, "messages": messages, "temperature": 0},
        headers={"Authorization": f"Bearer {_key('GROQ_API_KEY')}"},
    )
    return result["choices"][0]["message"]["content"]


def groq_vision(prompt: str, image_url: str, *, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> str:
    result = _post(
        "https://api.groq.com/openai/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]}]},
        headers={"Authorization": f"Bearer {_key('GROQ_API_KEY')}"},
    )
    return result["choices"][0]["message"]["content"]


def tavily_search(query: str, *, max_results: int = 3) -> dict[str, Any]:
    return _post(
        "https://api.tavily.com/search",
        {"api_key": _key("TAVILY_API_KEY"), "query": query,
         "max_results": max_results, "include_raw_content": False},
        headers={},
    )


def traceable(name: str) -> Callable:
    """Require LangSmith only when tracing is configured; otherwise mark tracing unavailable."""
    if not (os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")):
        def passthrough(function: Callable) -> Callable:
            return function
        return passthrough
    try:
        from langsmith import traceable as langsmith_traceable
    except ImportError as error:
        raise RuntimeError("Install the optional langsmith package to enable tracing") from error
    return langsmith_traceable(name=name)
