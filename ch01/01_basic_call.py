"""1장 실습 1 — LLM 기본 호출 (01_basic_call.py)

실행:
    python3 01_basic_call.py

하는 일:
  1) system + user 메시지로 한 번 호출하고, 응답의 네 조각(content · model ·
     finish_reason · usage)을 확인한다.
  2) 직전 assistant 답을 대화에 붙여 '이어 묻기'를 한다.
  3) temperature 0.0 과 1.0 에서 같은 질문의 답이 어떻게 달라지는지 비교한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import LLMResponse, call_llm, resolve_model, resolve_provider

SYSTEM_PROMPT = "당신은 친절한 AI 튜터입니다. 핵심만 한국어로 답하세요."
QUESTION = "AI 에이전트란 무엇인가요? 세 문장 이내로 답하세요."
FOLLOW_UP = "방금 답을 한 문장으로 줄여 주세요."


def print_response(title: str, resp: LLMResponse) -> None:
    print(f"\n── {title} " + "─" * 40)
    print(f"provider     : {resp.provider}")
    print(f"model        : {resp.model}")
    print(f"finish_reason: {resp.finish_reason}")
    print(f"tokens       : prompt {resp.prompt_tokens} + completion {resp.completion_tokens}"
          f" = total {resp.total_tokens}")
    print(f"content      : {resp.content}")


def main() -> None:
    provider = resolve_provider()
    print(f"사용할 제공자: {provider} (model: {resolve_model(provider)})")

    # ── 1) 기본 호출 — role 이 붙은 메시지 리스트를 보낸다 ───────────
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": QUESTION},
    ]
    first = call_llm(messages, temperature=0.3, max_tokens=512)
    print_response("1) 첫 질문", first)

    # ── 2) 이어 묻기 — LLM 은 상태가 없으므로 직전 답을 다시 넣는다 ──
    messages.append({"role": "assistant", "content": first.content})
    messages.append({"role": "user", "content": FOLLOW_UP})
    second = call_llm(messages, temperature=0.3, max_tokens=256)
    print_response("2) 이어 묻기 (assistant 메시지 포함)", second)

    # ── 3) temperature — 0 에 가까우면 똑같이, 높으면 다양하게 ───────
    prompt = [{"role": "user", "content": "AI 에이전트를 한 문장으로 소개해 주세요."}]
    print("\n── 3) temperature 비교 (같은 질문을 각 2회) " + "─" * 15)
    for temperature in (0.0, 1.0):
        for attempt in range(1, 3):
            resp = call_llm(prompt, temperature=temperature, max_tokens=120)
            print(f"[temperature={temperature}] {attempt}회차: {resp.content}")

    # ── 응답이 잘렸는지 확인하는 습관 ──────────────────────────────
    if "length" in (first.finish_reason, second.finish_reason):
        print("\n응답이 max_tokens 상한에 걸려 잘렸습니다. max_tokens 를 늘려 보세요.")


if __name__ == "__main__":
    main()
