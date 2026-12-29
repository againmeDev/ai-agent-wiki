"""10장 실습 05 — 멀티 에이전트: Subgraph · Command(goto=, update=) · Supervisor · Hand-off (05_langgraph_multi_agent.py)

실행: python3 05_langgraph_multi_agent.py   (준비: 같은 폴더에 lc_common.py 와 .env)
배우는 것: 노드 안에서 작은 그래프(Subgraph) 실행 · Command 로 다음 노드와 State 업데이트 반환 ·
          Supervisor 의 라우팅과 작업자 복귀 · Hand-off 와 hops 상한
"""
import argparse
import re

from lc_common import prepare_model

TOPIC = "AI 에이전트의 RAG 패턴"
SUPERVISOR_Q = f"{TOPIC} 에 대해 조사해서 설명해 주세요."
HANDOFF_Q = "주문 ORD-1002 노트북 890,000원 환불이 아직 안 됐어요. 결제 담당자 연결해 주세요."

# Subgraph 의 search 노드가 검색할 작은 로컬 지식 베이스 (LLM 없이 동작)
KNOWLEDGE = [
    ("RAG", "RAG(검색 증강 생성)는 질문과 관련된 문서를 먼저 검색해 프롬프트에 근거로 넣은 뒤 답을 생성하는 패턴이다."),
    ("Tool", "도구 호출은 LLM 이 tool_calls JSON 으로 제안하고 프로그램(ToolNode)이 실행해 결과(ToolMessage)를 되돌려주는 구조다."),
    ("Memory", "체크포인터는 thread_id 별 State 스냅샷을 저장해 승인 후 재개(HITL)와 Time Travel 을 가능하게 한다."),
    ("Supervisor", "Supervisor 패턴은 중앙 관리자 노드가 Command(goto=...) 로 다음 작업자를 고르는 멀티 에이전트 구조다."),
    ("RAG 평가", "RAG 품질은 검색 재현율(recall)과 답변의 근거 충실도(faithfulness)를 따로 측정해 평가한다."),
]


# ══════════════════════════════════════════════════════════════════
# 1. Subgraph — search → summarize 작은 그래프
# ══════════════════════════════════════════════════════════════════
def build_research_subgraph(model):
    from typing import TypedDict
    from langgraph.graph import StateGraph, START, END

    class ResearchState(TypedDict, total=False):
        topic: str
        raw: list[str]
        notes: str

    def search(state: ResearchState) -> dict:
        topic = state.get("topic", "")
        terms = [t for t in re.split(r"\s+", topic) if len(t) >= 2]
        hits = [f"{k}: {v}" for k, v in KNOWLEDGE
                if any(term.lower() in (k + " " + v).lower() for term in terms)]
        if not hits:
            hits = [f"{k}: {v}" for k, v in KNOWLEDGE[:3]]
        return {"raw": hits}

    def summarize(state: ResearchState) -> dict:
        ai = model.invoke([
            {"role": "system", "content": "검색 스니펫을 한국어 3줄 이내의 조사 노트로 요약하세요."},
            {"role": "user", "content": "\n".join(state.get("raw", []))},
        ])
        return {"notes": ai.content if isinstance(ai.content, str) else str(ai.content)}

    g = StateGraph(ResearchState)
    g.add_node("search", search)
    g.add_node("summarize", summarize)
    g.add_edge(START, "search")
    g.add_edge("search", "summarize")
    g.add_edge("summarize", END)
    return g.compile(name="research_subgraph")


# ══════════════════════════════════════════════════════════════════
# 2. Supervisor 패턴 — supervisor ⇄ (researcher | writer) with Command(goto=, update=)
# ══════════════════════════════════════════════════════════════════
def build_supervisor_graph(model):
    from typing import Annotated, Literal, TypedDict
    from langchain_core.messages import AnyMessage
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages
    from langgraph.types import Command
    from pydantic import BaseModel, Field

    class Route(BaseModel):
        """다음에 실행할 작업자 선택."""
        next: Literal["researcher", "writer", "FINISH"] = Field(description="다음 작업자 또는 FINISH")
        reason: str = Field(description="선택 근거 한 줄")

    class TeamState(TypedDict, total=False):
        messages: Annotated[list[AnyMessage], add_messages]
        topic: str
        raw: list[str]
        notes: str
        draft: str
        next: str
        iterations: int

    research_app = build_research_subgraph(model)

    def supervisor(state: TeamState) -> Command:
        iterations = int(state.get("iterations", 0)) + 1
        if iterations > 6:                        # 안전장치: 핑퐁이 길어지면 강제 종료
            return Command(goto=END, update={"next": "FINISH", "iterations": iterations})
        router = model.with_structured_output(Route)
        decision = router.invoke([
            {"role": "system", "content": (
                "당신은 팀 관리자(Supervisor)입니다. "
                "notes 가 비어 있으면 researcher, notes 는 있고 draft 가 없으면 writer, "
                "둘 다 있으면 FINISH 를 고르세요."
            )},
            {"role": "user", "content": (
                f"topic: {state.get('topic')}\n"
                f"notes: {state.get('notes') or '(없음)'}\n"
                f"draft: {state.get('draft') or '(없음)'}"
            )},
        ])
        goto = END if decision.next == "FINISH" else decision.next
        print(f"      supervisor 결정: {decision.next} ({decision.reason})")
        return Command(goto=goto, update={"next": decision.next, "iterations": iterations})

    def researcher(state: TeamState) -> Command:
        out = research_app.invoke({"topic": state.get("topic", ""), "raw": [], "notes": ""})
        print(f"      subgraph: search {len(out.get('raw', []))}건 → summarize 완료")
        return Command(
            goto="supervisor",
            update={"raw": out.get("raw", []), "notes": out.get("notes", "")},
        )

    def writer(state: TeamState) -> Command:
        ai = model.invoke([
            {"role": "system", "content": "조사 노트만 근거로 3~4문장의 설명문을 한국어로 작성하세요."},
            {"role": "user", "content": f"주제: {state.get('topic')}\n조사 노트:\n{state.get('notes')}"},
        ])
        text = ai.content if isinstance(ai.content, str) else str(ai.content)
        return Command(goto="supervisor", update={"draft": text, "messages": [ai]})

    g = StateGraph(TeamState)
    g.add_node("supervisor", supervisor)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_edge(START, "supervisor")
    return g.compile()


# ══════════════════════════════════════════════════════════════════
# 3. Hand-off 네트워크 — triage → billing → human
# ══════════════════════════════════════════════════════════════════
def build_handoff_graph(model):
    from typing import Annotated, Literal, TypedDict
    from langchain_core.messages import AIMessage, AnyMessage
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages
    from langgraph.types import Command
    from pydantic import BaseModel, Field

    class Handoff(BaseModel):
        """고객 문의를 어느 작업자에게 넘길지."""
        to: Literal["billing", "tech", "human"] = Field(description="넘길 작업자")
        reason: str = Field(description="이유 한 줄")

    class BillingDecision(BaseModel):
        """결제 담당자의 처리 결정."""
        action: Literal["answer", "handoff"] = Field(description="answer=직접 답변, handoff=상담원 이관")
        reply: str = Field(description="고객에게 보낼 답변 또는 이관 사유")

    class HandoffState(TypedDict, total=False):
        messages: Annotated[list[AnyMessage], add_messages]
        active_agent: str
        hops: int

    def triage(state: HandoffState) -> Command:
        router = model.with_structured_output(Handoff)
        decision = router.invoke([
            {"role": "system", "content": (
                "고객센터 접수 담당자입니다. 결제·환불·주문금액은 billing, 앱 오류·사용법은 tech, "
                "그 외나 화난 고객은 human 으로 넘기세요."
            )},
            *state["messages"],
        ])
        hops = int(state.get("hops", 0)) + 1
        print(f"      triage → {decision.to}: {decision.reason}")
        return Command(goto=decision.to, update={
            "active_agent": decision.to, "hops": hops,
            "messages": [AIMessage(content=f"[handoff] triage → {decision.to}: {decision.reason}")],
        })

    def billing(state: HandoffState) -> Command:
        decider = model.with_structured_output(BillingDecision)
        d = decider.invoke([
            {"role": "system", "content": (
                "결제 담당자입니다. 50만원을 넘는 환불은 상담원 승인이 필요하므로 handoff, "
                "간단한 결제 문의는 answer 로 답하세요."
            )},
            *state["messages"],
        ])
        hops = int(state.get("hops", 0)) + 1
        if d.action == "handoff" and hops <= 4:
            print(f"      billing → human: {d.reply}")
            return Command(goto="human", update={
                "active_agent": "human", "hops": hops,
                "messages": [AIMessage(content=f"[handoff] billing → human: {d.reply}")],
            })
        ai = AIMessage(content=d.reply)
        print(f"      billing 답변(직접 처리): {d.reply[:60]}")
        return Command(goto=END, update={"active_agent": "billing", "hops": hops, "messages": [ai]})

    def tech(state: HandoffState) -> Command:
        ai = model.invoke([
            {"role": "system", "content": "앱 기술 지원 담당자입니다. 고객에게 해결 방법을 두 문장으로 안내하세요."},
            *state["messages"],
        ])
        return Command(goto=END, update={"active_agent": "tech", "messages": [ai]})

    def human(state: HandoffState) -> Command:
        ai = model.invoke([
            {"role": "system", "content": "상담원입니다. 고객에게 이관을 사과하며 접수번호 TKT-2041 로 안내하세요."},
            *state["messages"],
        ])
        return Command(goto=END, update={"active_agent": "human", "messages": [ai]})

    g = StateGraph(HandoffState)
    g.add_node("triage", triage)
    g.add_node("billing", billing)
    g.add_node("tech", tech)
    g.add_node("human", human)
    g.add_edge(START, "triage")
    return g.compile()


def _preview_update(update: dict) -> str:
    parts = []
    for key, value in update.items():
        if key == "messages" and isinstance(value, list):
            for m in value:
                text = m.content if isinstance(m.content, str) else str(m.content)
                parts.append(f"messages+[{type(m).__name__}: {text[:50]!r}]")
        elif isinstance(value, str):
            parts.append(f"{key}={value[:55]!r}")
        else:
            parts.append(f"{key}={str(value)[:55]}")
    return ", ".join(parts)


# ══════════════════════════════════════════════════════════════════
# 4. 데모 실행
# ══════════════════════════════════════════════════════════════════
def run_demo(model) -> int:
    sep = "─" * 72
    print("═" * 72)
    print("  10장 실습 05 — 멀티 에이전트: Subgraph · Command(goto=, update=) · Supervisor · Hand-off")
    print("═" * 72)

    # ── [A] Supervisor + Subgraph ────────────────────────────────
    print("[A] Supervisor 패턴 — supervisor ⇄ researcher(subgraph: search→summarize) ⇄ writer")
    sup = build_supervisor_graph(model)
    state: dict = {"topic": TOPIC, "messages": [{"role": "user", "content": SUPERVISOR_Q}]}
    print("    스텝별 흐름 (stream_mode='updates'):")
    for step, chunk in enumerate(sup.stream(state, config={"recursion_limit": 25}, stream_mode="updates"), 1):
        for node, update in chunk.items():
            update = update if isinstance(update, dict) else {"value": update}
            print(f"    [{step}] {node:<11} {_preview_update(update)}")
            state.update(update)
    print("  [A 결과]")
    print(f"    iterations={state.get('iterations')} / next={state.get('next')}")
    print(f"    notes: {str(state.get('notes'))[:160]!r}")
    print(f"    draft: {str(state.get('draft'))[:300]!r}")
    print(sep)

    # ── [B] Hand-off 네트워크 ─────────────────────────────────────
    print("[B] Hand-off 네트워크 — triage → billing → (고액 환불) human")
    hgraph = build_handoff_graph(model)
    hstate: dict = {"messages": [{"role": "user", "content": HANDOFF_Q}]}
    route: list[str] = []
    for step, chunk in enumerate(hgraph.stream(hstate, config={"recursion_limit": 15}, stream_mode="updates"), 1):
        for node, update in chunk.items():
            route.append(node)
            print(f"    [{step}] {node:<8} {_preview_update(update)}")
            if isinstance(update, dict):
                hstate.update(update)
    print("    경로:", " → ".join(route))
    print(f"    active_agent={hstate.get('active_agent')} / hops={hstate.get('hops')}")
    last = hstate.get("messages", [])[-1] if hstate.get("messages") else ""
    print(f"    최종 답변: {str(getattr(last, 'content', last))[:300]}")
    print(sep)
    print("실제 LLM 호출 순서:")
    print("  [A] supervisor.with_structured_output(Route) → researcher(subgraph: LLM summarize 1번)")
    print("      → supervisor.with_structured_output(Route) → writer(model.invoke 1번)")
    print("      → supervisor.with_structured_output(Route) → FINISH")
    print("  [B] triage.with_structured_output(Handoff) → billing.with_structured_output(BillingDecision)")
    print("      → human(model.invoke 1번) → END")
    return 0


# ══════════════════════════════════════════════════════════════════
# 5. CLI
# ══════════════════════════════════════════════════════════════════
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="10장 05: LangGraph 멀티 에이전트(Supervisor·Hand-off·Subgraph)")
    p.add_argument("--provider", choices=["openai", "anthropic", "deepseek", "ollama"], default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model, exit_code = prepare_model(args.provider)
    if model is None:
        return exit_code or 0
    try:
        return run_demo(model)
    except Exception as exc:
        print(f"[실행 오류] {type(exc).__name__}: {exc}")
        print("  · 키/네트워크/모델 이름(.env 의 OPENAI_MODEL · DEEPSEEK_MODEL 등)을 확인해 보세요.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
