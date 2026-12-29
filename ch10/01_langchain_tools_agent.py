"""10장 실습 01 — LangChain 기본: @tool · 구조화 출력 · create_agent (01_langchain_tools_agent.py)

실행: python3 01_langchain_tools_agent.py   (준비: 같은 폴더에 lc_common.py 와 .env)
배우는 것: @tool 로 도구 스키마 만들기 · with_structured_output 으로 검증된 객체 받기 ·
          create_agent 로 ReAct 루프(model → tools → model …) 돌리기
"""
import argparse
import json
import os

from lc_common import prepare_model, print_message_trace

DEFAULT_QUESTION = "주문 ORD-1002 노트북을 환불하고 싶어요. 주문 정보를 조회하고 환불 가능한지 알려주세요."

ORDERS = {
    "ORD-1002": {"item": "노트북", "paid": 890000, "days_since_delivery": 5, "status": "배송 완료"},
    "ORD-1003": {"item": "모니터", "paid": 320000, "days_since_delivery": 25, "status": "배송 완료"},
}

SYSTEM_PROMPT = (
    "당신은 쇼핑몰 고객 지원 에이전트입니다. "
    "주문·환불 질문에는 반드시 제공된 도구를 먼저 호출해 사실을 확인하고, "
    "도구 결과에 있는 내용만으로 한국어로 간결하게 답하세요."
)


# ══════════════════════════════════════════════════════════════════
# 1. @tool — 평범한 함수를 도구 스키마로
# ══════════════════════════════════════════════════════════════════
def build_tools():
    from langchain_core.tools import tool

    @tool
    def lookup_order(order_id: str) -> str:
        """주문번호(예: ORD-1002)로 주문 정보를 조회한다. 상품명·결제금액·수령 후 경과일을 돌려준다."""
        order = ORDERS.get(order_id.strip().upper())
        if order is None:
            return f"주문 {order_id} 를 찾을 수 없습니다."
        return (f"주문 {order_id}: {order['item']}, 결제 {order['paid']:,}원, "
                f"수령 {order['days_since_delivery']}일 차, 상태 {order['status']}")

    @tool
    def refund_policy(days_since_delivery: int) -> str:
        """수령 경과일(일)을 입력하면 환불 가능 여부와 정책 문구를 돌려준다."""
        if days_since_delivery <= 14:
            return "수령 14일 이내: 미개봉이면 전액 환불이 가능합니다."
        return "수령 14일 초과: 자동 환불이 불가능하며 상담원 이관이 필요합니다."

    return [lookup_order, refund_policy]


# ══════════════════════════════════════════════════════════════════
# 2. create_agent — ReAct 에이전트 (LangChain 1.x 표준)
# ══════════════════════════════════════════════════════════════════
def build_agent(model, tools):
    """create_agent(model, tools=..., system_prompt=...) → 컴파일된 LangGraph 그래프.

    내부 루프: model 노드가 tool_calls 를 내면 tools 노드(ToolNode)가 실행 →
    ToolMessage 를 messages 에 붙여 다시 model 노드로. tool_calls 가 없으면 종료.
    """
    from langchain.agents import create_agent
    return create_agent(model=model, tools=tools, system_prompt=SYSTEM_PROMPT)


# ══════════════════════════════════════════════════════════════════
# 3. 데모 실행
# ══════════════════════════════════════════════════════════════════
def run_demo(model, question: str = DEFAULT_QUESTION) -> int:
    from typing import Literal
    from pydantic import BaseModel, Field

    sep = "─" * 72
    print("═" * 72)
    print("  10장 실습 01 · LangChain @tool · 구조화 출력 · create_agent(ReAct)")
    print("═" * 72)
    print(f"  모델: {model.__class__.__name__} / model={getattr(model, 'model', getattr(model, 'model_name', '?'))}")
    print(f"  LangSmith 추적: {'ON' if os.getenv('LANGSMITH_TRACING', '').lower() == 'true' else 'OFF (.env 에 LANGSMITH_TRACING=true 를 넣으면 켜진다)'}")
    print(sep)

    # ── [1] @tool 이 만든 도구 스키마 ─────────────────────────────
    tools = build_tools()
    print("[1] @tool 이 자동 생성한 도구 스키마 (LLM 의 tools 파라미터로 그대로 전달되는 모양)")
    for t in tools:
        schema = t.args_schema.model_json_schema() if getattr(t, "args_schema", None) else {}
        props = schema.get("properties", {})
        required = schema.get("required", [])
        print(f"  · {t.name}: {t.description}")
        print(f"      parameters: {json.dumps(props, ensure_ascii=False)}  required={required}")
    print("  → LLM 은 이름·설명·파라미터 스키마만 보고 '언제 어떤 인자로' 호출할지 스스로 정합니다.")
    print(sep)

    # ── [2] 도구 직접 실행 (LLM 없이) ─────────────────────────────
    print("[2] 도구 직접 실행 — @tool 로 감싼 함수는 .invoke({인자}) 로 바로 부를 수도 있습니다.")
    print(f"  lookup_order.invoke({{'order_id': 'ORD-1002'}}) → {tools[0].invoke({'order_id': 'ORD-1002'})}")
    print(sep)

    # ── [3] 구조화 출력 (with_structured_output) ──────────────────
    class TicketSummary(BaseModel):
        """고객 문의를 상담 티켓 한 건으로 정리한 결과."""
        order_id: str | None = Field(default=None, description="주문번호 (예: ORD-1002). 없으면 null")
        intent: Literal["refund", "delivery", "other"] = Field(description="문의 의도")
        urgency: Literal["low", "medium", "high"] = Field(description="긴급도")
        summary: str = Field(description="한국어 한 줄 요약")

    print("[3] 구조화 출력 — model.with_structured_output(TicketSummary)")
    print("    LLM 이 스키마에 맞는 JSON 을 내면 Pydantic 이 타입·선택지를 검증해 객체로 돌려줍니다.")
    classifier = model.with_structured_output(TicketSummary)
    ticket = classifier.invoke([
        {"role": "system", "content": "고객 문의를 상담 티켓으로 정리하세요."},
        {"role": "user", "content": "주문 ORD-1002 노트북을 환불하고 싶어요. 급해요!"},
    ])
    print("    결과 타입:", type(ticket).__name__)
    print("    결과 JSON:", ticket.model_dump_json(indent=2).replace("\n", "\n    "))
    print(sep)

    # ── [4] create_agent — 실제 ReAct 루프 ────────────────────────
    print("[4] create_agent — 모델이 tool_calls 를 내면 ToolNode 가 실행하고 관찰을 다시 모델에 전달")
    print(f"    질문: {question}")
    agent = build_agent(model, tools)
    result = agent.invoke({"messages": [{"role": "user", "content": question}]},
                          config={"recursion_limit": 12})
    messages = result["messages"]
    print("    대화 트레이스 (HumanMessage → AIMessage(tool_calls) → ToolMessage → AIMessage(최종)):")
    print_message_trace(messages)
    final = messages[-1].content if messages else ""
    print(sep)
    print("[최종 답변]")
    print(f"  {final}")
    print(sep)
    print("실제 LLM 에서 일어난 호출 순서:")
    print("  1) messages(user) → model.invoke(messages, tools=[lookup_order, refund_policy])")
    print("  2) LLM 응답: AIMessage(content='', tool_calls=[{'name': 'lookup_order', 'args': {'order_id': 'ORD-1002'}}])")
    print("  3) ToolNode 가 lookup_order 실행 → ToolMessage(content='주문 ORD-1002: 노트북, 결제 890,000원, 수령 5일 차 …')")
    print("  4) ToolMessage 를 붙여 다시 LLM 호출 → 필요하면 refund_policy 도 호출 → 최종 AIMessage(content='…')")
    return 0


# ══════════════════════════════════════════════════════════════════
# 4. CLI
# ══════════════════════════════════════════════════════════════════
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="10장 01: LangChain @tool · 구조화 출력 · create_agent")
    p.add_argument("--provider", choices=["openai", "anthropic", "deepseek", "ollama"], default=None,
                   help="사용할 LLM 제공자 (기본: .env 의 LLM_PROVIDER 또는 API 키 자동 감지)")
    p.add_argument("--question", default=DEFAULT_QUESTION, help="에이전트에게 물어볼 질문")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model, exit_code = prepare_model(args.provider)
    if model is None:
        return exit_code or 0
    try:
        return run_demo(model, args.question)
    except Exception as exc:                      # API 키 오류·네트워크 오류 등은 짧게 안내
        print(f"[실행 오류] {type(exc).__name__}: {exc}")
        print("  · 키/네트워크/모델 이름(.env 의 OPENAI_MODEL · DEEPSEEK_MODEL 등)을 확인해 보세요.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
