"""Provider-agnostic LLM chat + tool-calling client (OpenAI-compatible, Ollama, and stub)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from nav_agent.config import LLMConfig

MAX_API_RETRIES = 3


class LLMClientError(RuntimeError):
    """Raised when the LLM backend fails after bounded retries."""


@dataclass(frozen=True)
class ToolCallRequest:
    """Normalized tool call requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """Normalized assistant message returned by an LLM."""

    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)


class LLMClientProtocol(Protocol):
    """Interface shared by live and stubbed LLM clients."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        ...


class LiveLLMClient:
    """HTTP client supporting OpenAI-compatible endpoints and local Ollama."""

    def __init__(
        self,
        config: LLMConfig,
        max_retries: int = MAX_API_RETRIES,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.max_retries = max_retries
        self._client = http_client

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.config.provider == "ollama":
                    return self._chat_ollama(messages, tools)
                return self._chat_openai_compatible(messages, tools)
            except (httpx.HTTPError, ValueError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(0.5 * (2**attempt), 2.0))
                    continue
        raise LLMClientError(
            f"LLM request failed after {self.max_retries} retries ({self.config.provider}): {last_error}"
        )

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        if self._client is not None:
            resp = self._client.post(
                url, json=payload, headers=headers, timeout=self.config.timeout_s
            )
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise httpx.HTTPStatusError(
                    f"{exc} | body: {resp.text[:500]}",
                    request=exc.request,
                    response=exc.response,
                ) from exc
            return resp.json()

        with httpx.Client(timeout=self.config.timeout_s) as client:
            resp = client.post(url, json=payload, headers=headers)
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise httpx.HTTPStatusError(
                    f"{exc} | body: {resp.text[:500]}",
                    request=exc.request,
                    response=exc.response,
                ) from exc
            return resp.json()

    def _chat_openai_compatible(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        if not self.config.api_key:
            raise ValueError("LLM_API_KEY (or OPENAI_API_KEY) is not set.")

        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
        }
        data = self._post_json(url, payload, headers)
        message = data["choices"][0]["message"]
        content = message.get("content") or ""

        parsed_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                args = json.loads(raw_args) if raw_args.strip() else {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                raise ValueError(f"Unexpected tool arguments type: {type(raw_args)}")
            parsed_calls.append(
                ToolCallRequest(
                    id=tc.get("id") or f"call_{idx}",
                    name=fn["name"],
                    arguments=args,
                )
            )
        return LLMResponse(content=content, tool_calls=parsed_calls)

    def _chat_ollama(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        url = f"{self.config.base_url}/api/chat"
        headers = {"Content-Type": "application/json"}
        # Convert OpenAI tool role messages cleanly for Ollama if needed.
        ollama_messages: list[dict[str, Any]] = []
        for msg in messages:
            cleaned = dict(msg)
            if cleaned.get("role") == "assistant" and "tool_calls" in cleaned:
                tc_list = []
                for tc in cleaned["tool_calls"]:
                    fn = tc.get("function", {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args) if args.strip() else {}
                    tc_list.append({"function": {"name": fn.get("name"), "arguments": args}})
                cleaned["tool_calls"] = tc_list
            ollama_messages.append(cleaned)

        payload = {
            "model": self.config.model,
            "messages": ollama_messages,
            "tools": tools,
            "stream": False,
            "options": {"temperature": 0.0},
        }
        data = self._post_json(url, payload, headers)
        message = data["message"]
        content = message.get("content") or ""

        parsed_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                args = json.loads(raw_args) if raw_args.strip() else {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                raise ValueError(f"Unexpected Ollama tool arguments type: {type(raw_args)}")
            parsed_calls.append(
                ToolCallRequest(
                    id=tc.get("id") or f"ollama_call_{idx}",
                    name=fn["name"],
                    arguments=args,
                )
            )
        return LLMResponse(content=content, tool_calls=parsed_calls)


class StubLLMClient:
    """Offline stubbed LLM returning scripted responses or raising scripted failures."""

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._responses:
            return LLMResponse(
                content="No more scripted responses.",
                tool_calls=[],
            )
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt
