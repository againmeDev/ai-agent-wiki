"""10장 실습 02 — LangGraph 핵심: StateGraph · 조건부 분기 · 순환 · recursion_limit (02_langgraph_state_graph.py)

실행: python3 02_langgraph_state_graph.py   (준비: 같은 폴더에 lc_common.py 와 .env)
배우는 것: TypedDict State + add_messages · add_conditional_edges 로 의도별 분기 ·
          review 반려 → 같은 노드로 순환 · GraphRecursionError 로 무한 순환 차단
"""
import argparse

from lc_common import prepare_model

DEFAULT_QUESTION = "주문 ORD-1002 노트북을 환불하고 싶어요."

CLASSIFY_PROMPT = (
    "고객 문의를 refund(환불·반품) / tech(오류·버그·사용법) / general(그 외) 중 하나로 분류하세요. "
    "reason 에는 한 줄 근거를 적으세요."
)

DRAFT_SYSTEM = {
    "refund": (
        "당신은 쇼핑몰 환불 담당자입니다. 수령 14일 이내이면 미개봉 시 전액 환불이 가능하고, "
        "그 외에는 상담원 이관이 필요하다고 두 문장 이내로 답하세요. 출처 표기는 넣지 마세요."
    ),
    "tech": (
        "당신은 앱 기술 지원 담당자입니다. 앱 재시작·업데이트 등 기본 점검을 두 문장 이내로 안내하세요. "
        "출처 표기는 넣지 마세요."
    ),
    "general": (
        "당신은 쇼핑몰 안내 담당자입니다. 일반 문의에 두 문장 이내로 친절히 답하세요. 출처 표기는 넣지 마세요."
    ),
}
RETRY_FEEDBACK = (
    "이전 답변에 출처 표기가 없습니다. 답변 끝에 반드시 [출처: 정책 P-01] 형식의 출처를 붙여 다시 답하세요."
)


# ══════════════════════════════════════════════════════════════════
# 1. StateGraph 구성 — build_graph(model) 가 컴파일된 그래프를 돌려준다
# ══════════════════════════════════════════════════════════════════
def build_graph(model):
    from typing import Annotated, Literal, TypedDict
    from langchain_core.messages import AnyMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages
    from pydantic import BaseModel, Field

    class IntentResult(BaseModel):
        """고객 문의 의도 분류 결과."""
        intent: Literal["refund", "tech", "general"] = Field(description="문의 의도")
        reason: str = Field(description="분류 근거 한 줄")

    class SupportState(TypedDict, total=False):
        messages: Annotated[list[AnyMessage], add_messages]  # 이어 붙이기 reducer
        intent: str
        attempts: int
        answer: str
        review_ok: bool
        feedback: str

    def classify(state: SupportState) -> dict:
        """의도를 구조화 출력으로 분류한다. (LLM 호출 1번)"""
        classifier = model.with_structured_output(IntentResult)
        result = classifier.invoke([
            {"role": "system", "content": CLASSIFY_PROMPT},
            *state["messages"],
        ])
        return {"intent": result.intent, "attempts": state.get("attempts", 0)}

    def route_by_intent(state: SupportState) -> str:
        """조건부 엣지의 라우터 — State 를 보고 다음 노드 이름을 돌려준다."""
        return state.get("intent", "general")

    def make_draft_node(intent_name: str):
        def draft(state: SupportState) -> dict:
            attempts = int(state.get("attempts", 0)) + 1
            prompt_messages: list[dict] = [{"role": "system", "content": DRAFT_SYSTEM[intent_name]}]
            if state.get("feedback"):
                prompt_messages.append({"role": "system", "content": state["feedback"]})
            prompt_messages.extend(state["messages"])
            ai = model.invoke(prompt_messages)
            text = ai.content if isinstance(ai.content, str) else str(ai.content)
            return {"answer": text, "attempts": attempts, "messages": [ai]}
        return draft

    def review(state: SupportState) -> dict:
        """검토(규칙 기반). 출처가 없거나 너무 짧으면 반려한다 → 순환 트리거."""
        answer = (state.get("answer") or "").strip()
        ok = len(answer) >= 20 and "출처" in answer
        return {"review_ok": ok, "feedback": "" if ok else RETRY_FEEDBACK}

    def route_after_review(state: SupportState) -> str:
        """통과 → END, 반려 → 같은 의도 노드로 되돌림(최대 3회)."""
        if state.get("review_ok") or state.get("attempts", 0) >= 3:
            return END
        return state.get("intent", "general")

    g = StateGraph(SupportState)
    g.add_node("classify", classify)
    g.add_node("refund_node", make_draft_node("refund"))
    g.add_node("tech_node", make_draft_node("tech"))
    g.add_node("general_node", make_draft_node("general"))
    g.add_node("review", review)

    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        route_by_intent,
        {"refund": "refund_node", "tech": "tech_node", "general": "general_node"},
    )
    for node in ("refund_node", "tech_node", "general_node"):
        g.add_edge(node, "review")
    g.add_conditional_edges(
        "review",
        route_after_review,
        {"refund": "refund_node", "tech": "tech_node", "general": "general_node", END: END},
    )
    # 최종 State 를 get_state() 로 확인하려고 InMemorySaver 를 붙인다 (03 에서 자세히)
    return g.compile(checkpointer=InMemorySaver())


def build_runaway_graph():
    """일부러 끝나지 않는 순환 그래프 — recursion_limit 데모용 (LLM 불필요)."""
    from typing import TypedDict
    from langgraph.graph import StateGraph, START

    class LoopState(TypedDict):
        attempts: int

    def loop_node(state: LoopState) -> dict:
        return {"attempts": state.get("attempts", 0) + 1}

    g = StateGraph(LoopState)
    g.add_node("loop", loop_node)
    g.add_edge(START, "loop")
    g.add_edge("loop", "loop")          # 자기 자신으로 영원히
    return g.compile()


# ══════════════════════════════════════════════════════════════════
# 2. 데모 실행
# ══════════════════════════════════════════════════════════════════
def run_demo(model, question: str = DEFAULT_QUESTION) -> int:
    sep = "─" * 72
    print("═" * 72)
    print("  10장 실습 02 · LangGraph StateGraph · 조건부 분기 · 순환 · recursion_limit")
    print("═" * 72)
    print("  그래프: START → classify ─┬─(refund)→ refund_node ─┐")
    print("                            ├─(tech)──→ tech_node ────┼→ review ─┬─(통과)→ END")
    print("                            └─(general)→ general_node ┘          └─(반려)→ 같은 의도 노드")
    print(sep)

    print("[1] stream(stream_mode='updates') — 노드가 끝날 때마다 바뀐 State 가 흘러나온다")
    print(f"    질문: {question}")
    graph = build_graph(model)
    cfg = {"configurable": {"thread_id": "state-demo-1"}, "recursion_limit": 15}
    state: dict = {"messages": [{"role": "user", "content": question}]}
    for chunk in graph.stream(state, config=cfg, stream_mode="updates"):
        for node, update in chunk.items():
            if not isinstance(update, dict):
                print(f"  · {node:<13} update={update!r}")
                continue
            keys = [k for k in update.keys()]
            preview = ""
            if "intent" in update:
                preview = f" intent={update['intent']}"
            if "answer" in update:
                preview = f" answer={str(update['answer'])[:70]!r}"
            if "review_ok" in update:
                preview = f" review_ok={update['review_ok']}"
            if "attempts" in update and "answer" not in update and "intent" not in update:
                preview = f" attempts={update['attempts']}"
            print(f"  · {node:<13} keys={keys}{preview}")
            state.update(update)
    final_state = graph.get_state(cfg).values or state
    print(sep)

    print("[2] 최종 State (get_state 로 확인)")
    print(f"    intent   : {final_state.get('intent')}")
    print(f"    attempts : {final_state.get('attempts')}  (1이면 한 번에 통과, 2 이상이면 반려 후 순환해서 재작성)")
    print(f"    review_ok: {final_state.get('review_ok')}")
    answer = final_state.get("answer", "")
    print("    answer   :")
    for line in str(answer).splitlines():
        print(f"      {line}")
    msgs = final_state.get("messages", [])
    print(f"    messages : {len(msgs)}개 ({', '.join(type(m).__name__ for m in msgs)})")
    print("    → add_messages reducer 덕분에 HumanMessage + 작성된 AIMessage 들이 대화 순서대로 붙어 있다.")
    print(sep)

    print("[3] recursion_limit — 끝나지 않는 순환은 GraphRecursionError 로 차단")
    from langgraph.errors import GraphRecursionError
    runaway = build_runaway_graph()
    try:
        runaway.invoke({"attempts": 0}, config={"recursion_limit": 6})
        print("    (오류가 나지 않았습니다 — 예상과 다름)")
    except GraphRecursionError as exc:
        print(f"    GraphRecursionError 잡음: {str(exc).splitlines()[0][:120]}")
        print("    → 운영 그래프는 노드 안의 카운터(attempts)와 recursion_limit 을 함께 걸어 무한 루프를 막습니다.")
    print(sep)
    print("실제 LLM 호출 순서 (질문 1개 기준, temperature=0):")
    print("  1) classify : with_structured_output(IntentResult).invoke(...) → IntentResult(intent='refund', reason='…')")
    print("  2) refund_node(1회차): invoke(...) → AIMessage(content='… (출처 없음)')  → review: review_ok=False")
    print("  3) refund_node(2회차): '출처 표기를 붙이라'는 system 지시 + 이전 대화 → AIMessage('… [출처: 정책 P-01]')")
    print("  4) review: review_ok=True → END")
    return 0


# ══════════════════════════════════════════════════════════════════
# 3. CLI
# ══════════════════════════════════════════════════════════════════
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="10장 02: LangGraph StateGraph · 분기 · 순환")
    p.add_argument("--provider", choices=["openai", "anthropic", "deepseek", "ollama"], default=None)
    p.add_argument("--question", default=DEFAULT_QUESTION)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model, exit_code = prepare_model(args.provider)
    if model is None:
        return exit_code or 0
    try:
        return run_demo(model, args.question)
    except Exception as exc:
        print(f"[실행 오류] {type(exc).__name__}: {exc}")
        print("  · 키/네트워크/모델 이름(.env 의 OPENAI_MODEL · DEEPSEEK_MODEL 등)을 확인해 보세요.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
