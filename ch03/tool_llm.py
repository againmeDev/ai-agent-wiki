"""3장 공통 모듈 — tool_llm.py

루트 llm_client.py 와 같은 .env · 제공자 선택 규칙을 그대로 따르면서,
LLM에 '도구 목록(tools)'을 함께 보내는 함수 chat_with_tools() 를 제공한다.

    from tool_llm import chat_with_tools

    turns = [{"role": "user", "content": "서울 날씨 어때?"}]
    turn = chat_with_tools(turns, registry, system_prompt="당신은 비서입니다.")
    turn.content     # 모델이 한 말 (빈 문자열일 수 있음)
    turn.tool_calls  # [ToolCall(id=..., name="get_weather", arguments={"city": "서울"})]

대화 기록(turns)에 넣을 수 있는 세 가지 모양
  {"role": "user", "content": "질문"}
  {"role": "assistant", "content": "...", "tool_calls": [ToolCall, ...]}
  {"role": "tool", "tool_call_id": "...", "name": "get_weather", "content": "{...json...}"}

제공자마다 다른 도구 형식
  · OpenAI / DeepSeek : tools=[{"type":"function","function":{...}}] → message.tool_calls
  · Anthropic         : tools=[{"name", "description", "input_schema"}] → content 안의 tool_use 블록
  · Ollama            : OpenAI 와 같은 tools 형식 → message.tool_calls (arguments 가 객체)
이 파일이 그 차이를 모두 같은 ToolCall 모양으로 바꿔 준다.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import resolve_model, resolve_provider


@dataclass
class ToolCall:
    """LLM이 '이 도구를 이런 인자로 불러 달라'고 제안한 것."""
    id: str
    name: str
    arguments: dict


@dataclass
class AssistantTurn:
    """모델의 한 턴 응답 — 한 말(content)과 도구 호출 제안(tool_calls)."""
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} 값이 비어 있습니다. .env 파일에 키를 채워 주세요.")
    return value


def _deepseek_client():
    from openai import OpenAI

    return OpenAI(
        api_key=_require_env("DEEPSEEK_API_KEY"),
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )


def _ollama_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


def _parse_arguments(raw: Any) -> dict:
    """도구 인자가 JSON 문자열이든 dict든 dict 로 맞춘다. 깨진 JSON 은 표시를 남겨 그대로 돌려준다."""
    if isinstance(raw, dict):
        return raw
    try:
        data = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError):
        return {"__invalid_json__": str(raw)}
    return data if isinstance(data, dict) else {"__invalid_json__": str(raw)}


# ── 대화 기록(turns)을 제공자 형식으로 바꾸는 함수들 ──────────────
def _openai_messages(turns: list[dict]) -> list[dict]:
    out: list[dict] = []
    for t in turns:
        if t["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": t["tool_call_id"], "content": t["content"]})
        elif t["role"] == "assistant":
            msg: dict = {"role": "assistant", "content": t.get("content") or ""}
            calls = t.get("tool_calls") or []
            if calls:
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)},
                    }
                    for c in calls
                ]
            out.append(msg)
        else:
            out.append({"role": "user", "content": t["content"]})
    return out


def _anthropic_messages(turns: list[dict]) -> list[dict]:
    out: list[dict] = []
    for t in turns:
        if t["role"] == "user":
            out.append({"role": "user", "content": t["content"]})
        elif t["role"] == "assistant":
            blocks: list[dict] = []
            if t.get("content"):
                blocks.append({"type": "text", "text": t["content"]})
            for c in (t.get("tool_calls") or []):
                blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments})
            if not blocks:
                blocks.append({"type": "text", "text": "(계속)"})
            out.append({"role": "assistant", "content": blocks})
        else:  # tool 결과 → Anthropic 은 user 메시지 안의 tool_result 블록으로 넣는다
            block = {"type": "tool_result", "tool_use_id": t["tool_call_id"], "content": t["content"]}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return out


def _ollama_messages(turns: list[dict]) -> list[dict]:
    out: list[dict] = []
    for t in turns:
        if t["role"] == "tool":
            out.append({"role": "tool", "tool_name": t.get("name", ""), "content": t["content"]})
        elif t["role"] == "assistant":
            msg: dict = {"role": "assistant", "content": t.get("content") or ""}
            calls = t.get("tool_calls") or []
            if calls:
                msg["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]
            out.append(msg)
        else:
            out.append({"role": "user", "content": t["content"]})
    return out


# ── 제공자별 호출 ────────────────────────────────────────────────
def _call_openai_like(client, model: str, turns: list[dict], registry,
                      system_prompt: str, temperature: float, max_tokens: int,
                      extra_body: dict | None = None) -> AssistantTurn:
    kwargs: dict = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}] + _openai_messages(turns),
        "tools": registry.openai_specs(),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    resp = client.chat.completions.create(**kwargs)
    msg = resp.choices[0].message
    calls = [
        ToolCall(id=tc.id, name=tc.function.name, arguments=_parse_arguments(tc.function.arguments))
        for tc in (msg.tool_calls or [])
    ]
    return AssistantTurn(content=msg.content or "", tool_calls=calls)


def _call_anthropic(model: str, turns: list[dict], registry,
                    system_prompt: str, temperature: float, max_tokens: int) -> AssistantTurn:
    from anthropic import Anthropic

    client = Anthropic(api_key=_require_env("ANTHROPIC_API_KEY"))
    resp = client.messages.create(
        model=model,
        system=system_prompt,
        messages=_anthropic_messages(turns),
        tools=registry.anthropic_specs(),
        temperature=temperature,
        max_tokens=max_tokens,  # Anthropic 은 max_tokens 를 반드시 넘겨야 한다
    )
    texts = [block.text for block in resp.content if block.type == "text"]
    calls = [
        ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {}))
        for block in resp.content
        if block.type == "tool_use"
    ]
    return AssistantTurn(content="".join(texts), tool_calls=calls)


def _call_ollama(model: str, turns: list[dict], registry,
                 system_prompt: str, temperature: float, max_tokens: int) -> AssistantTurn:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}] + _ollama_messages(turns),
        "tools": registry.openai_specs(),
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    request = urllib.request.Request(
        _ollama_url() + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as res:
        data = json.loads(res.read().decode("utf-8"))
    msg = data.get("message", {})
    calls: list[ToolCall] = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function", {})
        calls.append(ToolCall(
            id=tc.get("id") or f"ollama-call-{i + 1}",
            name=fn.get("name", ""),
            arguments=_parse_arguments(fn.get("arguments")),
        ))
    return AssistantTurn(content=msg.get("content") or "", tool_calls=calls)


def chat_with_tools(turns: list[dict], registry, *, system_prompt: str,
                    temperature: float = 0.0, max_tokens: int = 512,
                    provider: str | None = None) -> AssistantTurn:
    """도구 목록(tools)을 함께 보내고, 모델의 한 턴 응답(말 + tool_calls)을 돌려준다."""
    name = resolve_provider(provider)
    model = resolve_model(name)
    if name == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=_require_env("OPENAI_API_KEY"))
        return _call_openai_like(client, model, turns, registry, system_prompt, temperature, max_tokens)
    if name == "anthropic":
        return _call_anthropic(model, turns, registry, system_prompt, temperature, max_tokens)
    if name == "deepseek":
        # deepseek-flash 는 thinking 이 기본 ON 이므로, temperature·도구 호출이 그대로 동작하도록 끈다.
        return _call_openai_like(_deepseek_client(), model, turns, registry, system_prompt,
                                 temperature, max_tokens, extra_body={"thinking": {"type": "disabled"}})
    return _call_ollama(model, turns, registry, system_prompt, temperature, max_tokens)
