#!/usr/bin/env python3
"""3장 실습 3 — 실제 tool_calls로 에이전트 돌리기 (native_tool_agent.py)

실행:
    python3 native_tool_agent.py

하는 일:
  LLM이 'tool_calls(구조화된 JSON)'로 도구를 요청하면 → tool_registry 로 실행 →
  {"role": "tool", ...} 로 결과를 돌려주고 → 최종 답이 나올 때까지 반복한다.

  ReAct 를 글(Thought/Action)로 주고받는 대신, 제공자의 기본 tool_calls 형식을 쓴다.
  tool_llm.py 가 OpenAI · Anthropic · DeepSeek · Ollama 의 서로 다른 형식을 하나로 맞춰 주므로
  이 파일의 코드는 제공자가 바뀌어도 한 글자도 변하지 않는다.

준비: 루트의 llm_client.py 와 .env, 그리고 같은 폴더의 tool_registry.py, tool_llm.py 가 있어야 합니다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import resolve_model, resolve_provider
from tool_llm import chat_with_tools
from tool_registry import registry

SYSTEM_PROMPT = (
    "당신은 도구를 사용하는 유능한 비서입니다. "
    "날씨·환율·계산·사내 FAQ 질문은 반드시 주어진 도구를 사용해 확인한 뒤 답하세요. "
    "도구 결과에 없는 내용은 지어내지 말고, 확인할 수 없다고 답하세요. 한국어로 간결하게 답하세요."
)


def run_agent(question: str, max_iterations: int = 6, verbose: bool = True) -> dict:
    """turns 를 키워 가며 '모델 → 도구 실행 → 결과 전달 → 모델 …' 루프를 돈다."""
    turns: list[dict] = [{"role": "user", "content": question}]
    if verbose:
        print(f"\n  질문: {question}")

    for step in range(1, max_iterations + 1):
        turn = chat_with_tools(turns, registry, system_prompt=SYSTEM_PROMPT,
                               temperature=0.0, max_tokens=500)

        # 모델이 도구를 부르지 않고 말로 답했으면 끝
        if not turn.tool_calls:
            if verbose:
                print(f"  [{step}] Final Answer: {turn.content}")
            return {"status": "answered", "answer": turn.content, "steps": step}

        # 모델의 tool_calls 를 기록에 넣고, 각 도구를 실제로 실행해 결과를 tool 메시지로 붙인다
        turns.append({"role": "assistant", "content": turn.content, "tool_calls": turn.tool_calls})
        for call in turn.tool_calls:
            observation = registry.call(call.name, call.arguments)
            content = json.dumps(observation, ensure_ascii=False)
            turns.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content})
            if verbose:
                print(f"  [{step}] Action : {call.name}({json.dumps(call.arguments, ensure_ascii=False)})")
                print(f"      Observe: {content[:110]}{'…' if len(content) > 110 else ''}")

    if verbose:
        print(f"  ⚠ 최대 반복({max_iterations}회)에 도달했습니다. 사람에게 보고합니다.")
    return {"status": "max_iterations", "answer": "", "steps": max_iterations}


def main() -> None:
    print("═" * 70)
    print("  3장 · 실제 tool_calls 로 에이전트 돌리기 — 모델이 고르고 우리 코드가 실행한다")
    print("═" * 70)
    provider = resolve_provider()
    print(f"사용할 제공자: {provider} (model: {resolve_model(provider)})")

    questions = [
        "서울과 제주의 기온 차이는 몇 도인가요? 소수점 둘째 자리까지 알려주세요.",
        "환불 규정을 알려주세요.",
        "달의 날씨는 어때요?",
    ]
    results: list[dict] = []
    for i, question in enumerate(questions, 1):
        print("\n" + "─" * 70)
        print(f"  데모 {i}")
        res = run_agent(question, max_iterations=6)
        print(f"  ─ 종료 상태: {res['status']} (모델 호출 {res['steps']}회)")
        results.append(res)

    print("\n" + "─" * 70)
    print(f"  답한 질문: {sum(1 for r in results if r['status'] == 'answered')} / {len(results)}")
    print("  → 실무에서는 이렇게 제공자의 tool_calls 형식을 씁니다. 글 형식 ReAct 는 원리를 이해하기 위한 것입니다.")
    print("═" * 70)


if __name__ == "__main__":
    main()
