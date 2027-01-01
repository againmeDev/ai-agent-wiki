#!/usr/bin/env python3
"""2장 실습 — 정해진 형식으로 답 받기 (structured_output.py)

실행:
    python3 structured_output.py

하는 일:
  1) 고객 문의를 실제 LLM에 보내 'TicketAnalysis' 모양의 JSON으로 받는다.
  2) 응답에서 JSON 객체만 꺼내고(코드블록·앞뒤 인사말이 섞여 있어도),
  3) JSON Schema 규칙에 맞는지 미니 검증기로 검사한다.
  4) 규칙에 어긋나면 오류 문장을 그대로 LLM에게 다시 보내 고쳐 받는다(최대 3회).
  5) 3회 안에 못 고치면 멈추고 사람에게 넘긴다(escalate).
  6) 마지막으로, 일부러 만족할 수 없는 규칙을 써서 '재시도 소진 → 이관' 경로를 실제로 밟아 본다.

준비:
  루트의 llm_client.py 와 .env 를 두고 실행합니다.
  표준 라이브러리(json·re·dataclass)만으로 검증기를 직접 구현합니다.
"""
from __future__ import annotations

import copy
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import call_llm, resolve_model, resolve_provider


def hr(char: str = "─", width: int = 70) -> None:
    print(char * width)


# ══════════════════════════════════════════════════════════════════
# 1. 스키마 — "이런 모양의 JSON만 받겠다"는 약속서
# ══════════════════════════════════════════════════════════════════
TICKET_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "TicketAnalysis",
    "type": "object",
    "additionalProperties": False,
    "required": ["category", "priority", "summary", "sentiment", "action_items"],
    "properties": {
        "category": {"type": "string", "enum": ["billing", "technical", "refund", "general"]},
        "priority": {"type": "integer", "minimum": 1, "maximum": 5},
        "summary": {"type": "string", "minLength": 5, "maxLength": 120},
        "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
        "action_items": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 5,
        },
        "order_id": {"type": ["string", "null"]},
    },
}


# ══════════════════════════════════════════════════════════════════
# 2. 미니 JSON 검증기 — JSON Schema의 핵심 규칙만 직접 구현
# ══════════════════════════════════════════════════════════════════
_TYPE_CHECKS = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    # 파이썬에서는 bool이 int의 하위 타입이라, True가 integer 검사를 통과하지 않게 따로 막는다.
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate(data, schema: dict, path: str = "$") -> list[str]:
    """data가 schema에 맞는지 검사해 '오류 메시지 목록'을 돌려준다. (빈 리스트 = 통과)"""
    errors: list[str] = []

    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_TYPE_CHECKS[t](data) for t in types):
            actual = type(data).__name__
            errors.append(f"{path}: 타입이 {types} 중 하나여야 하는데 {actual} 값({data!r})이 왔습니다.")
            return errors  # 타입이 틀리면 그 안을 더 들여다볼 의미가 없어 여기서 멈춘다

    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path}: {data!r} 은(는) 허용된 값 {schema['enum']} 중 하나가 아닙니다.")

    if isinstance(data, str):
        if "minLength" in schema and len(data) < schema["minLength"]:
            errors.append(f"{path}: 길이가 {schema['minLength']}자 이상이어야 합니다(현재 {len(data)}자).")
        if "maxLength" in schema and len(data) > schema["maxLength"]:
            errors.append(f"{path}: 길이가 {schema['maxLength']}자 이하여야 합니다(현재 {len(data)}자).")

    if isinstance(data, (int, float)) and not isinstance(data, bool):
        if "minimum" in schema and data < schema["minimum"]:
            errors.append(f"{path}: {data} 은(는) 최솟값 {schema['minimum']} 이상이어야 합니다.")
        if "maximum" in schema and data > schema["maximum"]:
            errors.append(f"{path}: {data} 은(는) 최댓값 {schema['maximum']} 이하여야 합니다.")

    if isinstance(data, dict):
        for key in schema.get("required", []):
            if key not in data:
                errors.append(f"{path}: 필수 키 '{key}'가 없습니다.")
        props = schema.get("properties", {})
        for key, value in data.items():
            if key in props:
                errors.extend(validate(value, props[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: 허용되지 않은 키 '{key}'가 있습니다.")

    if isinstance(data, list):
        if "minItems" in schema and len(data) < schema["minItems"]:
            errors.append(f"{path}: 항목이 최소 {schema['minItems']}개 필요합니다(현재 {len(data)}개).")
        if "maxItems" in schema and len(data) > schema["maxItems"]:
            errors.append(f"{path}: 항목이 최대 {schema['maxItems']}개까지만 허용됩니다(현재 {len(data)}개).")
        if "items" in schema:
            for i, item in enumerate(data):
                errors.extend(validate(item, schema["items"], f"{path}[{i}]"))

    return errors


# ══════════════════════════════════════════════════════════════════
# 3. JSON 꺼내기 — 코드블록·앞뒤 인사말이 섞여 있어도 객체만 정확히 추출
# ══════════════════════════════════════════════════════════════════
FENCE = "`" * 3   # 코드블록을 감싸는 백틱 세 개 (마크다운 안에서 깨지지 않게 문자열로 조립)


class JsonExtractionError(ValueError):
    """응답 글에서 JSON 객체를 꺼내지 못했을 때."""


def extract_json_object(text: str) -> dict:
    """LLM 응답 글에서 '첫 번째 완전한 JSON 객체'를 꺼내 dict로 돌려준다."""
    # (a) 백틱 세 개로 감싼 코드블록이 있으면 그 안을 우선 사용
    match = re.search(FENCE + r"(?:json)?\s*\n?(.*?)" + FENCE, text, re.DOTALL | re.IGNORECASE)
    candidate = match.group(1).strip() if match else text.strip()

    # (b) 첫 '{' 부터 시작해 중괄호 짝을 세어 정확히 닫히는 곳까지 자른다.
    #     문자열 안의 '{', '}' 와 이스케이프(\")는 세지 않도록 상태를 추적한다.
    start = candidate.find("{")
    if start == -1:
        raise JsonExtractionError("응답에 JSON 객체('{' ... '}')가 없습니다.")
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(candidate)):
        ch = candidate[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = candidate[start:i + 1]
                    try:
                        data = json.loads(snippet)
                    except json.JSONDecodeError as exc:
                        raise JsonExtractionError(f"중괄호는 닫혔지만 JSON 문법 오류: {exc}") from exc
                    if not isinstance(data, dict):
                        raise JsonExtractionError("JSON 객체({...})가 아닙니다.")
                    return data
    raise JsonExtractionError("JSON 객체의 중괄호가 끝까지 닫히지 않았습니다(응답이 잘렸을 수 있음).")


# ══════════════════════════════════════════════════════════════════
# 4. 검증을 통과한 dict → 타입이 있는 객체
# ══════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class TicketAnalysis:
    category: str
    priority: int
    summary: str
    sentiment: str
    action_items: list[str]
    order_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "TicketAnalysis":
        return cls(
            category=data["category"],
            priority=data["priority"],
            summary=data["summary"],
            sentiment=data["sentiment"],
            action_items=list(data["action_items"]),
            order_id=data.get("order_id"),
        )


# ══════════════════════════════════════════════════════════════════
# 5. 핵심: 구조화 출력 생성 루프 (꺼내기 → 검증 → 오류 피드백 → 다시 받기)
# ══════════════════════════════════════════════════════════════════
class StructuredOutputError(RuntimeError):
    """정해진 횟수 안에 유효한 구조화 출력을 얻지 못했을 때."""


def build_system_prompt(schema: dict) -> str:
    return (
        "고객 문의를 읽고 아래 JSON Schema에 맞는 JSON 객체 하나만 출력하세요. "
        "설명·인사말·코드블록 표시는 붙이지 마세요.\n"
        + json.dumps(schema, ensure_ascii=False)
    )


def generate_structured(question: str, schema: dict, max_attempts: int = 3,
                        verbose: bool = True) -> tuple[dict, int]:
    """(통과한 data, 성공한 시도 번호)를 돌려준다. 실패하면 StructuredOutputError."""
    messages: list[dict] = [
        {"role": "system", "content": build_system_prompt(schema)},
        {"role": "user", "content": question},
    ]
    last_feedback = "(오류 없음)"

    for attempt in range(1, max_attempts + 1):
        resp = call_llm(messages, temperature=0.0, max_tokens=600)
        raw = resp.content
        if verbose:
            preview = raw.replace("\n", " ")[:78]
            print(f"    · 시도 {attempt} 원문: {preview}{'…' if len(raw) > 78 else ''}")

        # ① JSON 꺼내기
        try:
            data = extract_json_object(raw)
        except JsonExtractionError as exc:
            last_feedback = f"- 응답에서 JSON 객체를 꺼내지 못했습니다: {exc}"
            if verbose:
                print(f"      ✗ JSON 추출 실패: {exc}")
        else:
            # ② 스키마 검증
            errors = validate(data, schema)
            if not errors:
                if verbose:
                    print(f"      ✓ 검증 통과 (시도 {attempt}회, 이번 호출 토큰 {resp.total_tokens})")
                return data, attempt
            last_feedback = "\n".join(f"- {e}" for e in errors)
            if verbose:
                print(f"      ✗ 검증 실패 {len(errors)}건:")
                for err in errors:
                    print(f"         - {err}")

        # ③ 오류를 그대로 다음 요청에 붙여 다시 묻는다.
        #    LLM은 상태가 없으므로 '이전 응답'을 assistant 메시지로 다시 넣어야 맥락이 이어진다.
        messages.append({"role": "assistant", "content": raw.strip() or "(빈 응답)"})
        messages.append({
            "role": "user",
            "content": (
                "이전 응답이 스키마 검증에 실패했습니다. 아래 오류를 고쳐 "
                "JSON 객체 하나만 다시 출력하세요.\n" + last_feedback
            ),
        })

    raise StructuredOutputError(f"{max_attempts}회 시도에도 유효한 JSON을 얻지 못했습니다.\n마지막 오류:\n{last_feedback}")


# ══════════════════════════════════════════════════════════════════
# 6. 데모 실행
# ══════════════════════════════════════════════════════════════════
INQUIRIES: list[str] = [
    "어제 노트북 주문(ORD-1002) 결제가 두 번 찍혔어요. 바로 환불해 주세요. 정말 황당하네요.",
    "앱이 로그인할 때마다 튕겨요. 통장에 돈은 나갔는데 서비스는 못 쓰고 있어요.",
    "신규 입사자 온보딩 일정이 궁금합니다. 다음 주 월요일에 입사합니다.",
    "내일 회의 시간 변경이 가능한가요?",
]


def show_schema() -> None:
    print("\n[1] 목표 스키마: TicketAnalysis (고객 문의 분석 결과)")
    for key, spec in TICKET_SCHEMA["properties"].items():
        required = "필수" if key in TICKET_SCHEMA["required"] else "선택"
        print(f"  · {key:<12} type={spec['type']}  {required}  {spec.get('enum', '')}")


def show_validator_check() -> None:
    """LLM을 부르지 않고, 손으로 적은 '일부러 틀린 값'으로 검증기와 꺼내기가 하는 일을 확인한다."""
    print("\n[2] 검증기 체험 — 일부러 규칙을 어긴 값으로 오류 메시지를 직접 확인해 봅니다")
    wrong = {
        "category": "payment",
        "priority": "높음",
        "summary": "앱 로그인 오류",
        "sentiment": "negative",
        "action_items": ["오류 로그 확인"],
    }
    print("     검사할 값:", json.dumps(wrong, ensure_ascii=False))
    errors = validate(wrong, TICKET_SCHEMA)
    print(f"     → 오류 {len(errors)}건:")
    for err in errors:
        print(f"         - {err}")

    print("\n     JSON이 아닌 평문을 넣으면:")
    try:
        extract_json_object("category=general, priority=1, summary=온보딩 일정 문의")
    except JsonExtractionError as exc:
        print(f"         - JsonExtractionError: {exc}")

    print("\n     앞뒤에 인사말과 중괄호가 든 문자열이 섞여도 꺼내는지 확인:")
    mixed = '앞말 {"summary": "중괄호 } 가 들어간 문자열", "category": "general"} 뒷말'
    print("         꺼낸 값:", extract_json_object(mixed))


def main() -> None:
    print()
    hr("═")
    print("  2장 · 정해진 형식으로 답 받기 — JSON 스키마로 검증하고, 틀리면 피드백으로 고쳐 받기")
    hr("═")

    provider = resolve_provider()
    print(f"사용할 제공자: {provider} (model: {resolve_model(provider)})")

    show_schema()
    show_validator_check()

    results: list[TicketAnalysis] = []
    for i, question in enumerate(INQUIRIES, 1):
        print(f"\n[{i + 2}] 문의 {i}: {question}")
        try:
            data, used = generate_structured(question, TICKET_SCHEMA, max_attempts=3)
            ticket = TicketAnalysis.from_dict(data)  # 검증을 통과한 dict → 타입 있는 객체
            results.append(ticket)
            print("  ▶ 결과 TicketAnalysis:")
            print(f"      category={ticket.category!r} priority={ticket.priority} sentiment={ticket.sentiment!r}")
            print(f"      summary={ticket.summary!r}")
            print(f"      action_items={ticket.action_items} order_id={ticket.order_id!r}")
            print(f"      (성공 시도 {used}회)")
        except StructuredOutputError as exc:
            print(f"  ⚠ {exc}")
            print("  ▶ 안전장치: 이 문의는 사람이 직접 처리하도록 이관(escalate)합니다. (무한 재시도 금지)")

    # 재시도 소진 → 이관 경로를 실제 호출로 밟아 본다.
    # priority에 "최소 10, 최대 5"라는 만족할 수 없는 규칙을 넣으면, 모델이 무엇을 내든 검증을 통과할 수 없다.
    print("\n[7] 재시도가 끝까지 실패하면? — 일부러 만족할 수 없는 규칙을 넣어 '이관' 경로를 실제로 밟아 봅니다")
    impossible_schema = copy.deepcopy(TICKET_SCHEMA)
    impossible_schema["properties"]["priority"] = {"type": "integer", "minimum": 10, "maximum": 5}
    try:
        generate_structured(INQUIRIES[0], impossible_schema, max_attempts=2)
    except StructuredOutputError as exc:
        print(f"  ⚠ {exc}")
        print("  ▶ 안전장치: 이 문의는 사람이 직접 처리하도록 이관(escalate)합니다. (무한 재시도 금지)")

    print(f"\n총 {len(INQUIRIES)}건 중 {len(results)}건이 검증을 통과해 TicketAnalysis 로 변환되었습니다.")
    print("  → JSON 문자열을 그냥 믿지 않고, 스키마 검증 + dataclass 변환까지 해야 '코드가 쓰는 데이터'가 됩니다.")
    hr("═")
    print("  다음 장: 3장 — 도구 쓰기와 생각-행동 반복 (Tool Calling & ReAct)")
    hr("═")


if __name__ == "__main__":
    main()
