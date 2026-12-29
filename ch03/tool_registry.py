#!/usr/bin/env python3
"""3장 실습 1 — 도구 등록소 (tool_registry.py)

실행:
    python3 tool_registry.py

하는 일:
  LLM에게 쥐여 줄 도구(이름 + 설명 + 인자 스키마 + 실제 함수)를 한곳에 등록하고,
  LLM이 보내 온 tool_call(도구 이름 + 인자 JSON)을 '안전하게' 실행하는 ToolRegistry를 만든다.

  이 파일을 직접 실행하면 LLM 없이도 도구들이 맞게 동작하는지([1]~[4]) 확인할 수 있다.
  · LLM에게 보내는 도구 설명서를 OpenAI 형식과 Anthropic 형식으로 만들어 본다.
  · 정상 호출 / 잘못된 호출(0으로 나누기, 위험한 수식, 없는 도시, 필수 인자 누락, 깨진 JSON, 없는 도구)이
    모두 예외로 프로그램을 죽이지 않고 {"ok": false, "error": ...} 로 바뀌어 돌아오는지 본다.

도구 4종은 학습용 예시 데이터(고정값)를 씁니다. 표준 라이브러리만 필요합니다.
"""
from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass
from typing import Any, Callable


def hr(char: str = "─", width: int = 70) -> None:
    print(char * width)


# ══════════════════════════════════════════════════════════════════
# 1. 도구 자료구조와 레지스트리
# ══════════════════════════════════════════════════════════════════
class ToolError(Exception):
    """도구가 '모델에게 알려줄 만한 오류'를 냈을 때 쓰는 예외."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict          # 인자 객체의 JSON Schema
    func: Callable[..., Any]


_TYPE_CHECKS = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate_arguments(schema: dict, args: dict) -> list[str]:
    """도구 인자(schema)에 맞는지 검사해 오류 메시지 목록을 돌려준다."""
    errors: list[str] = []
    for key in schema.get("required", []):
        if key not in args:
            errors.append(f"필수 인자 '{key}'가 없습니다.")
    props = schema.get("properties", {})
    for key, value in args.items():
        spec = props.get(key)
        if spec is None:
            if schema.get("additionalProperties") is False:
                errors.append(f"허용되지 않은 인자 '{key}'입니다.")
            continue
        expected = spec.get("type")
        if expected:
            types = expected if isinstance(expected, list) else [expected]
            if not any(_TYPE_CHECKS[t](value) for t in types):
                errors.append(f"인자 '{key}'는 {types} 타입이어야 합니다(받은 값: {value!r}).")
                continue
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"인자 '{key}'는 {spec['enum']} 중 하나여야 합니다(받은 값: {value!r}).")
    return errors


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # ── 등록: 데코레이터 방식 ─────────────────────────────────
    def tool(self, name: str, description: str, parameters: dict):
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self.add(Tool(name=name, description=description, parameters=parameters, func=func))
            return func
        return decorator

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"이미 등록된 도구입니다: {tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool:
        return self._tools[name]

    # ── LLM 에게 보내는 '도구 설명서(spec)' ────────────────────
    def openai_specs(self) -> list[dict]:
        """OpenAI Chat Completions 의 tools 파라미터 형식 (Ollama·DeepSeek 도 같은 형식)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._tools.values()
        ]

    def anthropic_specs(self) -> list[dict]:
        """Anthropic Messages API 의 tools 파라미터 형식."""
        return [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in self._tools.values()
        ]

    # ── 실행: 검증 → 실행 → 결과/오류 반환 ────────────────────
    def call(self, name: str, arguments: dict | str) -> dict:
        """LLM이 만든 tool_call 을 실행한다. 절대 예외를 밖으로 던지지 않고 dict 로 알려준다."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError as exc:
                return {"ok": False, "tool": name, "error": f"인자가 JSON 이 아닙니다: {exc}"}
        if name not in self._tools:
            return {"ok": False, "tool": name,
                    "error": f"'{name}' 도구는 없습니다. 사용 가능: {self.names()}"}
        if not isinstance(arguments, dict):
            return {"ok": False, "tool": name, "error": "인자는 JSON 객체({...})여야 합니다."}

        tool = self._tools[name]
        errors = validate_arguments(tool.parameters, arguments)
        if errors:
            return {"ok": False, "tool": name, "error": "인자 검증 실패: " + " / ".join(errors)}

        try:
            result = tool.func(**arguments)
            return {"ok": True, "tool": name, "result": result}
        except ToolError as exc:
            return {"ok": False, "tool": name, "error": str(exc)}
        except Exception as exc:  # 예상 못 한 버그도 모델에게 '오류 관찰'로 전달한다
            return {"ok": False, "tool": name, "error": f"도구 실행 중 오류: {type(exc).__name__}: {exc}"}


# ══════════════════════════════════════════════════════════════════
# 2. 안전한 계산기 — eval() 대신 AST로 허용된 연산만 실행
# ══════════════════════════════════════════════════════════════════
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expression: str) -> float:
    """사칙연산 수식만 허용. 함수 호출·속성 접근·이름 참조는 모두 거부한다."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"수식 문법이 잘못되었습니다: {exc.msg}") from exc

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ToolError("0으로 나눌 수 없습니다.")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        raise ToolError("허용되지 않은 수식입니다. 숫자와 + - * / ( ) 만 쓸 수 있습니다.")

    try:
        return _eval(tree)
    except OverflowError as exc:
        raise ToolError("계산 결과가 너무 큽니다.") from exc


# ══════════════════════════════════════════════════════════════════
# 3. 학습용 도구 4종 (예시 데이터 — 고정값)
# ══════════════════════════════════════════════════════════════════
registry = ToolRegistry()

_WEATHER = {
    "서울": {"temp_c": 2.5, "condition": "맑음", "fine_dust": "보통"},
    "부산": {"temp_c": 7.1, "condition": "구름 조금", "fine_dust": "좋음"},
    "대전": {"temp_c": 3.8, "condition": "흐림", "fine_dust": "보통"},
    "제주": {"temp_c": 9.4, "condition": "비", "fine_dust": "좋음"},
}
_FX = {"USD": 1450.5, "JPY": 9.65, "EUR": 1572.0, "CNY": 198.3}
_FAQ = [
    {"id": "FAQ-01", "title": "환불 규정", "text": "제품 수령 후 14일 이내, 미개봉 상태면 전액 환불됩니다. 개봉 시 7일 이내 교환만 가능합니다."},
    {"id": "FAQ-02", "title": "배송 기간", "text": "일반 배송은 결제 후 2~3 영업일, 제주·도서산간은 1~2일 더 걸립니다."},
    {"id": "FAQ-03", "title": "법인세 신고 일정", "text": "12월 결산 법인의 법인세 신고·납부 기한은 다음 해 3월 31일입니다."},
    {"id": "FAQ-04", "title": "비밀번호 재설정", "text": "로그인 화면의 '비밀번호 찾기'에서 가입 이메일로 인증코드를 받아 재설정합니다."},
]


@registry.tool(
    name="calculator",
    description="사칙연산 수식(+, -, *, /, 괄호)을 계산해 숫자를 돌려줍니다. 예: '(1200 + 800) * 1.1'",
    parameters={
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "계산할 수식"}},
        "required": ["expression"],
        "additionalProperties": False,
    },
)
def calculator(expression: str) -> dict:
    value = safe_eval(expression)
    if isinstance(value, float):
        value = round(value, 6)
        if value.is_integer():
            value = int(value)
    return {"expression": expression, "value": value}


@registry.tool(
    name="get_weather",
    description="도시 이름으로 현재 날씨(기온, 날씨, 미세먼지)를 조회합니다. 지원 도시: 서울, 부산, 대전, 제주",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string", "enum": ["서울", "부산", "대전", "제주"]}},
        "required": ["city"],
        "additionalProperties": False,
    },
)
def get_weather(city: str) -> dict:
    if city not in _WEATHER:
        raise ToolError(f"'{city}'은(는) 지원하지 않는 도시입니다. 지원: {list(_WEATHER)}")
    return {"city": city, **_WEATHER[city], "unit": "℃ (학습용 예시 데이터)"}


@registry.tool(
    name="get_exchange_rate",
    description="통화 코드(USD, JPY, EUR, CNY)의 원화 환율을 조회합니다. 1단위당 원(KRW).",
    parameters={
        "type": "object",
        "properties": {"currency": {"type": "string", "enum": ["USD", "JPY", "EUR", "CNY"]}},
        "required": ["currency"],
        "additionalProperties": False,
    },
)
def get_exchange_rate(currency: str) -> dict:
    currency = currency.upper()
    if currency not in _FX:
        raise ToolError(f"'{currency}' 통화는 지원하지 않습니다. 지원: {list(_FX)}")
    return {"currency": currency, "krw_per_unit": _FX[currency], "note": "학습용 예시 환율"}


@registry.tool(
    name="search_faq",
    description="사내 FAQ(환불, 배송, 세무 일정, 비밀번호 등)에서 질문과 관련된 항목을 검색합니다.",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string", "description": "검색어 또는 질문"}},
        "required": ["query"],
        "additionalProperties": False,
    },
)
def search_faq(query: str) -> list[dict]:
    tokens = [t for t in query.replace("?", " ").replace(".", " ").split() if len(t) >= 2]
    scored = []
    for item in _FAQ:
        hay = item["title"] + " " + item["text"]
        score = sum(1 for t in tokens if t in hay)
        if score:
            scored.append((score, item))
    scored.sort(key=lambda x: -x[0])
    return [item for _, item in scored[:2]]


# ══════════════════════════════════════════════════════════════════
# 4. 데모 실행 — LLM 없이 도구 등록소만 점검한다
# ══════════════════════════════════════════════════════════════════
def main() -> None:
    print()
    hr("═")
    print("  3장 · Tool Registry — LLM에게 '도구 설명서'만 주고, 실행은 우리 코드가 안전하게")
    hr("═")

    # ── [1] 등록된 도구 목록 ────────────────────────────────────
    print("\n[1] 등록된 도구 목록")
    for i, name in enumerate(registry.names(), 1):
        tool = registry.get(name)
        print(f"  {i}. {name:<18} — {tool.description[:56]}")

    # ── [2] LLM에게 보내는 도구 설명서 (spec) ────────────────────
    print("\n[2] LLM에게 보내는 도구 설명서 — OpenAI 형식 (calculator 1개)")
    calc_spec = next(s for s in registry.openai_specs() if s["function"]["name"] == "calculator")
    print(json.dumps(calc_spec, ensure_ascii=False, indent=2))
    print("\n  같은 도구를 Anthropic 형식으로는 이렇게 보낸다 (get_weather):")
    anth_spec = next(s for s in registry.anthropic_specs() if s["name"] == "get_weather")
    print(json.dumps(anth_spec, ensure_ascii=False, indent=2))

    # ── [3] 정상 호출 ──────────────────────────────────────────
    print("\n[3] 정상 호출 — 검증을 통과하면 실제 함수가 실행되고 결과를 dict 로 받는다")
    ok_calls = [
        ("calculator", {"expression": "(1200 + 800) * 1.1"}),
        ("get_weather", {"city": "서울"}),
        ("get_exchange_rate", {"currency": "USD"}),
        ("search_faq", {"query": "환불 규정 알려줘"}),
    ]
    for name, args in ok_calls:
        res = registry.call(name, args)
        print(f"  · {name}{json.dumps(args, ensure_ascii=False)}")
        print(f"      → {json.dumps(res, ensure_ascii=False)}")

    # ── [4] 잘못된 호출 — 오류도 '관찰 결과'로 돌려준다 ─────────────
    print("\n[4] 잘못된 호출 — 예외로 터뜨리지 않고 error 를 담아 돌려준다")
    bad_calls = [
        ("calculator", {"expression": "1 / 0"}),
        ("calculator", {"expression": "__import__('os').system('ls')"}),   # 위험한 수식 → 차단
        ("get_weather", {"city": "뉴욕"}),                                   # enum 에 없는 값
        ("get_weather", {}),                                                 # 필수 인자 누락
        ("calculator", '{"expression": "3 * 4"'),                            # 깨진 JSON 문자열
        ("delete_all_files", {}),                                            # 없는 도구
    ]
    for name, args in bad_calls:
        res = registry.call(name, args)
        print(f"  · {name}({args!r})")
        print(f"      → ok={res['ok']}  error={res.get('error')}")

    print()
    hr()
    print("  핵심: LLM은 '어떤 도구를 어떤 인자로'만 제안하고, 실제 실행·검증·차단은 ToolRegistry가 합니다.")
    print("  다음 파일: manual_react.py — 이 도구들로 ReAct 루프를 실제 LLM과 함께 돌려 봅니다.")
    hr("═")


if __name__ == "__main__":
    main()
