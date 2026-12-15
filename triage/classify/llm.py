
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass
class LLMLabels:
    category: str | None
    priority: str | None
    team: str | None
    reason: str = ""
    provider: str = ""


class LLMClassifier(Protocol):
    name: str

    def classify(self, text: str, choices: dict[str, list[str]]) -> LLMLabels: ...


PROMPT = """You route customer support and bug tickets.
Pick exactly one value for each field from the allowed lists.

Allowed category: {category}
Allowed priority: {priority} (P1 = urgent, P3 = low)
Allowed team: {team}

Ticket:
<ticket>
{text}
</ticket>

Answer with a single JSON object: {{"category": ..., "priority": ..., "team": ..., "reason": "<one sentence>"}}"""


def build_prompt(text: str, choices: dict[str, list[str]]) -> str:
    return PROMPT.format(
        category=", ".join(choices["category"]),
        priority=", ".join(choices["priority"]),
        team=", ".join(choices["team"]),
        text=text[:6000],
    )


def parse_reply(reply: str, choices: dict[str, list[str]], provider: str) -> LLMLabels:
    match = re.search(r"\{.*\}", reply, re.S)
    data: dict = {}
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = {}

    def pick(field: str) -> str | None:
        value = str(data.get(field) or "").strip()
        lookup = {c.lower(): c for c in choices[field]}
        return lookup.get(value.lower())

    return LLMLabels(
        category=pick("category"),
        priority=pick("priority"),
        team=pick("team"),
        reason=str(data.get("reason") or "")[:300],
        provider=provider,
    )


class MockLLM:

    name = "mock"

    def __init__(self, fixed: LLMLabels | None = None):
        self.fixed = fixed
        self.calls: list[str] = []

    def classify(self, text: str, choices: dict[str, list[str]]) -> LLMLabels:
        self.calls.append(text)
        if self.fixed is not None:
            return self.fixed
        low = text.lower()
        team = next((t for t in choices["team"] if t.split()[0].lower() in low), None)
        return LLMLabels(category=None, priority=None, team=team, reason="keyword match (mock)", provider=self.name)


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, api_key: str, model: str, base_url: str | None = None, client: httpx.Client | None = None):
        self.api_key = api_key
        self.model = model
        self.url = (base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        self.client = client or httpx.Client(timeout=30)

    def classify(self, text: str, choices: dict[str, list[str]]) -> LLMLabels:
        resp = self.client.post(
            self.url,
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={
                "model": self.model,
                "max_tokens": 300,
                "messages": [{"role": "user", "content": build_prompt(text, choices)}],
            },
        )
        resp.raise_for_status()
        blocks = resp.json().get("content", [])
        reply = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        return parse_reply(reply, choices, self.name)


class OpenAICompatibleLLM:
    name = "openai"

    def __init__(self, api_key: str, model: str, base_url: str | None = None, client: httpx.Client | None = None):
        self.api_key = api_key
        self.model = model
        self.url = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        self.client = client or httpx.Client(timeout=30)

    def classify(self, text: str, choices: dict[str, list[str]]) -> LLMLabels:
        resp = self.client.post(
            self.url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [{"role": "user", "content": build_prompt(text, choices)}],
            },
        )
        resp.raise_for_status()
        reply = resp.json()["choices"][0]["message"]["content"] or ""
        return parse_reply(reply, choices, self.name)


def make_llm(provider: str, api_key: str | None, model: str | None, base_url: str | None) -> LLMClassifier | None:
    provider = (provider or "none").lower()
    if provider in ("", "none", "off"):
        return None
    if provider == "mock":
        return MockLLM()
    if not api_key or not model:
        raise ValueError(f"LLM provider '{provider}' needs TRIAGE_LLM_API_KEY and TRIAGE_LLM_MODEL")
    if provider == "anthropic":
        return AnthropicLLM(api_key, model, base_url)
    if provider in ("openai", "openai-compatible"):
        return OpenAICompatibleLLM(api_key, model, base_url)
    raise ValueError(f"unknown LLM provider: {provider}")
