"""1장 공통 모듈 — llm_client.py

OpenAI · Anthropic · DeepSeek · Ollama 를 같은 함수로 호출한다.

    from llm_client import call_llm, stream_llm

    resp = call_llm([{"role": "user", "content": "안녕하세요"}])
    print(resp.content)

    for piece in stream_llm([{"role": "user", "content": "안녕하세요"}]):
        print(piece, end="", flush=True)

제공자는 .env 의 LLM_PROVIDER 로 고르거나, 비워 두면 값이 채워진 API 키로 자동 결정한다.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)  # 이 파일과 같은 폴더의 .env 를 읽는다 (이미 있는 환경변수가 우선)

SUPPORTED_PROVIDERS = ("openai", "anthropic", "deepseek", "ollama", "copilot", "customendpoint")
DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-5",
    "deepseek": "deepseek-flash",
    "ollama": "llama3.2",
    "copilot": "auto",
    "customendpoint": "auto",
}
VALID_ROLES = ("system", "user", "assistant")

Message = dict[str, str]


@dataclass
class LLMResponse:
    """제공자마다 다른 응답 모양을 하나로 맞춘 결과."""

    provider: str
    model: str
    content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} 값이 비어 있습니다. .env 파일에 키를 채워 주세요.")
    return value


def _validate_messages(messages: list[Message]) -> None:
    if not messages:
        raise ValueError("messages 가 비어 있습니다. 최소한 user 메시지 하나가 필요합니다.")
    for i, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if role not in VALID_ROLES:
            raise ValueError(f"messages[{i}].role 은 {VALID_ROLES} 중 하나여야 합니다: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"messages[{i}].content 가 비어 있습니다.")


def resolve_provider(provider: str | None = None) -> str:
    """사용할 제공자를 정한다. 인자 → LLM_PROVIDER → 값이 채워진 키 순서."""
    name = (provider or os.environ.get("LLM_PROVIDER") or "").strip().lower()
    if name:
        if name not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"지원하지 않는 제공자입니다: {name!r} "
                f"(가능: {', '.join(SUPPORTED_PROVIDERS)})"
            )
        return name
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("DEEPSEEK_API_KEY"):
        return "deepseek"
    if os.environ.get("OLLAMA_BASE_URL"):
        return "ollama"
    if shutil.which("copilot"):
        return "copilot"
    raise RuntimeError(
        ".env 에 사용할 제공자가 없습니다. OPENAI_API_KEY · ANTHROPIC_API_KEY · "
        "DEEPSEEK_API_KEY 중 하나를 채우거나, 로컬 Ollama 를 쓰려면 "
        "OLLAMA_BASE_URL=http://localhost:11434 를 설정하세요. "
        "GitHub Copilot CLI 가 설치되어 있으면 copilot 을 사용할 수 있습니다."
    )


def resolve_model(provider: str) -> str:
    """<PROVIDER>_MODEL 환경변수 값, 없으면 기본 모델."""
    return os.environ.get(f"{provider.upper()}_MODEL") or DEFAULT_MODELS[provider]


def _split_system(messages: list[Message]) -> tuple[str, list[Message]]:
    """Anthropic 은 system 을 messages 가 아니라 별도 인자로 받는다."""
    system_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
    dialogue = [m for m in messages if m["role"] != "system"]
    return system_text, dialogue


# ──────────────────────────────────────────────────────────────
# 제공자별 호출 — 모양이 다르면 여기서 LLMResponse 로 맞춘다
# ──────────────────────────────────────────────────────────────
def _call_openai(messages: list[Message], model: str,
                 temperature: float, max_tokens: int) -> LLMResponse:
    from openai import OpenAI

    client = OpenAI(api_key=_require_env("OPENAI_API_KEY"))
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    choice = resp.choices[0]
    usage = resp.usage
    return LLMResponse(
        provider="openai",
        model=resp.model,
        content=choice.message.content or "",
        finish_reason=choice.finish_reason or "",
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        total_tokens=usage.total_tokens if usage else 0,
    )


def _call_customendpoint(messages: list[Message], model: str,
                         temperature: float, max_tokens: int) -> LLMResponse:
    appdata = os.environ.get("APPDATA")
    if not appdata:
        raise RuntimeError("APPDATA 환경변수가 없어 VS Code customendpoint 설정을 찾을 수 없습니다.")
    path = Path(appdata) / "Code" / "User" / "chatLanguageModels.json"
    with path.open(encoding="utf-8") as f:
        vendors = json.load(f)
    for vendor in vendors:
        if vendor.get("vendor") != "customendpoint":
            continue
        for config in vendor.get("models", []):
            if config.get("id") == "auto":
                payload = json.dumps({
                    "model": config["id"],
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }).encode("utf-8")
                request = urllib.request.Request(
                    config["url"],
                    data=payload,
                    headers={
                        "Authorization": f"Bearer {vendor['apiKey']}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=120) as response:
                    body = json.loads(response.read().decode("utf-8"))
                choice = body["choices"][0]["message"]["content"]
                usage = body.get("usage") or {}
                return LLMResponse(
                    provider="customendpoint",
                    model=config.get("name", config["id"]),
                    content=choice or "",
                    finish_reason="stop",
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0),
                )
    raise RuntimeError("chatLanguageModels.json 에 model id 'auto'인 customendpoint가 없습니다.")


def _call_copilot(messages: list[Message], model: str) -> LLMResponse:
    """GitHub Copilot CLI 의 비대화형 -p 모드를 호출한다."""
    executable = shutil.which("copilot")
    if not executable:
        raise RuntimeError(
            "GitHub Copilot CLI(copilot)를 찾을 수 없습니다. "
            "CLI를 설치하고 copilot login 으로 로그인해 주세요."
        )

    prompt_parts = []
    for message in messages:
        role = message["role"]
        prompt_parts.append(f"<{role}>\n{message['content']}\n</{role}>")
    prompt = "\n\n".join(prompt_parts)
    command = [
        executable,
        "-p", prompt,
        "--silent",
        "--no-color",
        "--no-custom-instructions",
        "--no-ask-user",
        "--model", model,
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"GitHub Copilot CLI 실행에 실패했습니다: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "오류 메시지 없음"
        raise RuntimeError(
            f"GitHub Copilot CLI가 종료 코드 {result.returncode}로 실패했습니다: {detail}"
        )
    content = result.stdout.strip()
    if not content:
        raise RuntimeError("GitHub Copilot CLI가 빈 응답을 반환했습니다.")
    return LLMResponse(
        provider="copilot",
        model=model,
        content=content,
        finish_reason="stop",
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
    )


def _call_anthropic(messages: list[Message], model: str,
                    temperature: float, max_tokens: int) -> LLMResponse:
    from anthropic import Anthropic

    client = Anthropic(api_key=_require_env("ANTHROPIC_API_KEY"))
    system_text, dialogue = _split_system(messages)
    kwargs: dict = {
        "model": model,
        "messages": dialogue,
        "temperature": temperature,
        "max_tokens": max_tokens,  # Anthropic 은 max_tokens 를 반드시 넘겨야 한다
    }
    if system_text:
        kwargs["system"] = system_text
    resp = client.messages.create(**kwargs)
    content = "".join(block.text for block in resp.content if block.type == "text")
    return LLMResponse(
        provider="anthropic",
        model=resp.model,
        content=content,
        finish_reason=resp.stop_reason or "",
        prompt_tokens=resp.usage.input_tokens,
        completion_tokens=resp.usage.output_tokens,
        total_tokens=resp.usage.input_tokens + resp.usage.output_tokens,
    )


def _deepseek_client():
    from openai import OpenAI

    # DeepSeek 은 OpenAI 호환 API 라 openai SDK 에 base_url 만 바꿔 호출한다.
    return OpenAI(
        api_key=_require_env("DEEPSEEK_API_KEY"),
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )


def _call_deepseek(messages: list[Message], model: str,
                   temperature: float, max_tokens: int) -> LLMResponse:
    # deepseek-flash 는 thinking 이 기본 ON 이므로, temperature 가 동작하도록 끈다.
    client = _deepseek_client()
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"thinking": {"type": "disabled"}},
    )
    choice = resp.choices[0]
    usage = resp.usage
    return LLMResponse(
        provider="deepseek",
        model=resp.model,
        content=choice.message.content or "",
        finish_reason=choice.finish_reason or "",
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        total_tokens=usage.total_tokens if usage else 0,
    )


def _ollama_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


def _call_ollama(messages: list[Message], model: str,
                 temperature: float, max_tokens: int) -> LLMResponse:
    # Ollama 는 SDK 없이 표준 라이브러리 urllib 만으로 호출할 수 있다.
    payload = {
        "model": model,
        "messages": messages,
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
    content = data.get("message", {}).get("content", "")
    prompt_tokens = int(data.get("prompt_eval_count") or 0)
    completion_tokens = int(data.get("eval_count") or 0)
    return LLMResponse(
        provider="ollama",
        model=data.get("model", model),
        content=content,
        finish_reason=data.get("done_reason", "stop"),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


# ──────────────────────────────────────────────────────────────
# 공개 함수 — 실습 코드는 이 두 함수만 쓰면 된다
# ──────────────────────────────────────────────────────────────
def call_llm(
    messages: list[Message],
    *,
    temperature: float = 0.3,
    max_tokens: int = 512,
    provider: str | None = None,
) -> LLMResponse:
    """한 번 호출해 완성된 응답을 돌려준다."""
    _validate_messages(messages)
    name = resolve_provider(provider)
    model = resolve_model(name)
    if name == "openai":
        return _call_openai(messages, model, temperature, max_tokens)
    if name == "anthropic":
        return _call_anthropic(messages, model, temperature, max_tokens)
    if name == "deepseek":
        return _call_deepseek(messages, model, temperature, max_tokens)
    if name == "copilot":
        return _call_copilot(messages, model)
    if name == "customendpoint":
        return _call_customendpoint(messages, model, temperature, max_tokens)
    return _call_ollama(messages, model, temperature, max_tokens)


def _stream_openai(messages: list[Message], model: str,
                   temperature: float, max_tokens: int) -> Iterator[str]:
    from openai import OpenAI

    client = OpenAI(api_key=_require_env("OPENAI_API_KEY"))
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:          # usage 전용 청크 등 choices 가 비어 있는 경우
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def _stream_anthropic(messages: list[Message], model: str,
                      temperature: float, max_tokens: int) -> Iterator[str]:
    from anthropic import Anthropic

    client = Anthropic(api_key=_require_env("ANTHROPIC_API_KEY"))
    system_text, dialogue = _split_system(messages)
    kwargs: dict = {
        "model": model,
        "messages": dialogue,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if system_text:
        kwargs["system"] = system_text
    with client.messages.stream(**kwargs) as stream:
        for text in stream.text_stream:
            yield text


def _stream_deepseek(messages: list[Message], model: str,
                     temperature: float, max_tokens: int) -> Iterator[str]:
    client = _deepseek_client()
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        extra_body={"thinking": {"type": "disabled"}},
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def _stream_ollama(messages: list[Message], model: str,
                   temperature: float, max_tokens: int) -> Iterator[str]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    request = urllib.request.Request(
        _ollama_url() + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as res:
        for raw_line in res:           # Ollama 는 JSON 한 줄(NDJSON)씩 보내온다
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            data = json.loads(line)
            piece = data.get("message", {}).get("content", "")
            if piece:
                yield piece
            if data.get("done"):
                break


def stream_llm(
    messages: list[Message],
    *,
    temperature: float = 0.3,
    max_tokens: int = 512,
    provider: str | None = None,
) -> Iterator[str]:
    """토큰 조각(text)을 도착하는 대로 하나씩 내보내는 제너레이터."""
    _validate_messages(messages)
    name = resolve_provider(provider)
    model = resolve_model(name)
    if name == "openai":
        return _stream_openai(messages, model, temperature, max_tokens)
    if name == "anthropic":
        return _stream_anthropic(messages, model, temperature, max_tokens)
    if name == "deepseek":
        return _stream_deepseek(messages, model, temperature, max_tokens)
    if name == "customendpoint":
        raise RuntimeError("customendpoint 제공자는 현재 스트리밍을 지원하지 않습니다.")
    return _stream_ollama(messages, model, temperature, max_tokens)
