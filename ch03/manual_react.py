#!/usr/bin/env python3
"""3장 실습 2 — 실제 LLM으로 ReAct 루프 돌리기 (manual_react.py)

실행:
    python3 manual_react.py

ReAct 루프의 뼈대 (에이전트의 심장)
    반복:
      1) Thought      : 모델이 지금까지의 관찰을 보고 '다음에 뭘 할지' 생각한다.
      2) Action       : 도구 이름 + 인자(JSON)를 고른다.  (또는 Final Answer 로 끝낸다)
      3) Observation  : 우리 코드가 도구를 실행한 결과(또는 오류)를 다시 모델에게 돌려준다.
    → Final Answer 가 나오거나, max_iterations 에 도달하면 멈춘다.

이 파일에서는 '생각하는 자리(planner)'에 진짜 LLM을 넣는다.
  · 1장의 llm_client.call_llm() 으로 지금까지의 기록(Observation 포함)을 매번 다시 보내고,
  · LLM이 'Thought: / Action: 도구 / Action Input: {JSON}' 또는 'Thought: / Final Answer:' 형식으로
    답하면, 우리 코드가 그 형식을 해석해 도구를 실행한다.
  · 이 장의 tool_registry.py 에 등록된 도구 4종을 그대로 쓴다.

준비: 루트의 llm_client.py 와 .env, 그리고 같은 폴더의 tool_registry.py 가 있어야 합니다.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import call_llm, resolve_model, resolve_provider
from tool_registry import registry


def hr(char: str = "─", width: int = 70) -> None:
    print(char * width)


# ══════════════════════════════════════════════════════════════════
# 1. LLM에게 보여 주는 '도구 메뉴'와 ReAct 지시문
# ══════════════════════════════════════════════════════════════════
def build_tool_menu() -> str:
    """레지스트리에 등록된 도구를 모델이 읽을 수 있는 글로 풀어 쓴다."""
    lines: list[str] = []
    for spec in registry.openai_specs():
        fn = spec["function"]
        params = fn["parameters"]
        props = json.dumps(params.get("properties", {}), ensure_ascii=False)
        required = params.get("required", [])
        lines.append(f"- {fn['name']}: {fn['description']}")
        lines.append(f"    인자: {props} / 필수: {required}")
    return "\n".join(lines)


REACT_SYSTEM_PROMPT = (
    "당신은 도구를 써서 질문에 답하는 AI 에이전트입니다.\n"
    "아래 두 형식 중 '하나만' 출력하세요. 설명이나 인사말은 덧붙이지 마세요.\n\n"
    "형식 A (도구를 쓸 때):\n"
    "Thought: 다음에 무엇을 할지 한 줄\n"
    "Action: 도구_이름\n"
    'Action Input: {"인자": "값"}\n\n'
    "형식 B (최종 답을 말할 때):\n"
    "Thought: 왜 답할 수 있는지 한 줄\n"
    "Final Answer: 최종 답\n\n"
    "사용할 수 있는 도구:\n"
    + build_tool_menu()
    + "\n\n규칙:\n"
    "- 숫자 계산은 도구 없이 하지 말고 calculator 로 하세요.\n"
    "- Observation(도구 결과)에 없는 사실은 지어내지 마세요.\n"
    "- 도구가 오류를 돌려주면 그 이유를 보고 인자를 고치거나, 확인할 수 없다고 Final Answer 로 답하세요."
)


def build_user_message(question: str, steps: list[dict]) -> str:
    """질문 + 지금까지의 Thought/Action/Observation 기록을 하나의 글로 이어 붙인다."""
    lines = [f"질문: {question}", "", "지금까지의 기록:"]
    if not steps:
        lines.append("(아직 없음)")
    for i, step in enumerate(steps, 1):
        if step["thought"]:
            lines.append(f"[{i}] Thought: {step['thought']}")
        else:
            lines.append(f"[{i}] (Thought 없음)")
        lines.append(f"Action: {step['tool']}")
        lines.append(f"Action Input: {json.dumps(step['args'], ensure_ascii=False)}")
        lines.append(f"Observation: {json.dumps(step['observation'], ensure_ascii=False)}")
    lines.append("")
    lines.append("이제 다음 한 단계만 출력하세요.")
    return "\n".join(lines)


def llm_planner(question: str, steps: list[dict]) -> str:
    """planner 자리: 매번 기록 전체를 LLM에 다시 보내고 한 단계를 받는다."""
    messages = [
        {"role": "system", "content": REACT_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(question, steps)},
    ]
    resp = call_llm(messages, temperature=0.0, max_tokens=400)
    return resp.content


# ══════════════════════════════════════════════════════════════════
# 2. ReAct 출력 파서 — 모델이 쓴 글에서 Thought / Action / Final Answer 를 꺼낸다
# ══════════════════════════════════════════════════════════════════
def parse_react_output(text: str) -> dict:
    """모델의 한 턴 출력을 해석한다.
    형식 A) Thought: ... / Action: 도구이름 / Action Input: {"인자": "값"}
    형식 B) Thought: ... / Final Answer: 최종 답변
    """
    final = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)
    if final:
        thought = re.search(r"Thought:\s*(.+?)(?=\nFinal Answer:|$)", text, re.DOTALL)
        return {
            "type": "final",
            "thought": thought.group(1).strip() if thought else "",
            "answer": final.group(1).strip(),
        }
    action = re.search(r"Action:\s*([A-Za-z_][A-Za-z0-9_]*)", text)
    action_input = re.search(r"Action Input:\s*(\{.*?\})", text, re.DOTALL)
    if not action or not action_input:
        return {"type": "invalid", "raw": text, "reason": "Action/Action Input 또는 Final Answer 가 없습니다."}
    try:
        args = json.loads(action_input.group(1))
    except json.JSONDecodeError as exc:
        return {"type": "invalid", "raw": text, "reason": f"Action Input 이 JSON 이 아닙니다: {exc}"}
    if not isinstance(args, dict):
        return {"type": "invalid", "raw": text, "reason": "Action Input 은 JSON 객체({...})여야 합니다."}
    thought = re.search(r"Thought:\s*(.+?)(?=\nAction:|$)", text, re.DOTALL)
    return {
        "type": "action",
        "thought": thought.group(1).strip() if thought else "",
        "tool": action.group(1),
        "args": args,
    }


# ══════════════════════════════════════════════════════════════════
# 3. ReAct 루프 본체
# ══════════════════════════════════════════════════════════════════
def run_react(question: str, planner: Callable[[str, list[dict]], str],
              max_iterations: int = 8, verbose: bool = True) -> dict:
    """planner(question, steps) → ReAct 텍스트를 반복 호출하며 Action 을 실행한다.

    반환: {"status": "answered" | "max_iterations", "answer": ..., "steps": [...], "iterations": n}
    """
    steps: list[dict] = []
    if verbose:
        print(f"\n  질문: {question}")

    for it in range(1, max_iterations + 1):
        raw = planner(question, steps)
        parsed = parse_react_output(raw)

        # 형식 B — 최종 답이 나오면 끝
        if parsed["type"] == "final":
            if verbose:
                print(f"  [{it}] Thought : {parsed['thought']}")
                print(f"      Final   : {parsed['answer']}")
            return {"status": "answered", "answer": parsed["answer"], "steps": steps, "iterations": it}

        # 형식이 깨졌으면 — 그 사실을 관찰로 돌려주고 다음 반복에서 다시 받는다
        if parsed["type"] == "invalid":
            observation = {
                "ok": False,
                "error": "출력 형식을 해석하지 못했습니다. Thought/Action/Action Input 또는 "
                         "Thought/Final Answer 형식으로 다시 출력하세요. (" + parsed["reason"] + ")",
            }
            steps.append({"thought": "", "tool": "(형식 오류)", "args": {}, "observation": observation})
            if verbose:
                print(f"  [{it}] ⚠ 형식을 해석하지 못했습니다: {parsed['reason']}")
            continue

        # 형식 A — 도구를 실행하고 결과(또는 오류)를 관찰로 기록한다
        tool, args = parsed["tool"], parsed["args"]
        observation = registry.call(tool, args)
        steps.append({"thought": parsed["thought"], "tool": tool, "args": args, "observation": observation})
        if verbose:
            print(f"  [{it}] Thought : {parsed['thought']}")
            print(f"      Action  : {tool}({json.dumps(args, ensure_ascii=False)})")
            obs_text = json.dumps(observation, ensure_ascii=False)
            print(f"      Observe : {obs_text[:110]}{'…' if len(obs_text) > 110 else ''}")

    if verbose:
        print(f"  ⚠ 최대 반복({max_iterations}회)에 도달했습니다. 무한 루프를 막기 위해 중단하고 사람에게 보고합니다.")
    return {"status": "max_iterations", "answer": "", "steps": steps, "iterations": max_iterations}


def always_same_action(question: str, steps: list[dict]) -> str:
    """(루프 상한 시험용) 같은 도구만 계속 다시 고르는 규칙 함수 — LLM이 엉뚱하게 굴 때를 대신해 본다."""
    return ('Thought: 다시 확인해 봐야겠습니다.\n'
            'Action: get_weather\nAction Input: {"city": "서울"}')


# ══════════════════════════════════════════════════════════════════
# 4. 데모 실행
# ══════════════════════════════════════════════════════════════════
def main() -> None:
    print()
    hr("═")
    print("  3장 · ReAct 루프 — Thought → Action → Observation → … → Final Answer")
    hr("═")
    provider = resolve_provider()
    print(f"사용할 제공자: {provider} (model: {resolve_model(provider)})")
    print("  [루프 그림] 생각(Thought) → 도구 호출(Action) → 결과 관찰(Observation) → 다시 생각 ↑")

    questions = [
        "서울과 제주의 기온 차이는 몇 도인가요? 소수점 둘째 자리까지 알려주세요.",
        "1달러가 몇 원인지 확인하고, 250달러는 원으로 얼마인지 계산해 주세요.",
        "달의 날씨는 어때요?",
        "환불 규정을 알려주세요.",
    ]
    results: list[dict] = []
    for i, question in enumerate(questions, 1):
        print()
        hr()
        print(f"  데모 {i}")
        res = run_react(question, llm_planner, max_iterations=8)
        print(f"  ─ 종료 상태: {res['status']} (반복 {res['iterations']}회, 도구 호출 {len(res['steps'])}회)")
        results.append(res)

    print()
    hr()
    print("  루프 상한 확인 — 같은 도구만 계속 고르는 규칙 함수로 max_iterations 가 멈추는지 시험")
    res = run_react("서울 날씨는?", always_same_action, max_iterations=3)
    print(f"  ─ 종료 상태: {res['status']} (반복 {res['iterations']}회) → 사람에게 보고하거나 오류 응답")

    print()
    hr("═")
    print("  정리")
    print("    · ReAct 루프는 '모델을 부른다 → 출력을 해석한다 → 도구를 실행한다 → 기록에 붙인다'의 반복입니다.")
    print("    · 실제 LLM은 문장 대신 tool_calls(JSON) 형식을 주기도 합니다 — native_tool_agent.py 에서 이어서 봅니다.")
    hr("═")


if __name__ == "__main__":
    main()
