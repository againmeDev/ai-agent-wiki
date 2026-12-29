"""10장 실습 03 — 메모리 · 체크포인터 · interrupt(HITL) · Time Travel (03_langgraph_memory_hitl.py)

실행: python3 03_langgraph_memory_hitl.py   (준비: 같은 폴더에 lc_common.py 와 .env)
배우는 것: MemorySaver/SqliteSaver + thread_id · interrupt() 로 멈추고 Command(resume=...) 로 재개 ·
          get_state_history · update_state 로 과거로 되감기(fork)
"""
import argparse
import re
import tempfile
from pathlib import Path

from lc_common import prepare_model

ORDERS = {
    "ORD-1002": {"item": "노트북", "paid": 890000, "days": 5},
    "ORD-1003": {"item": "모니터", "paid": 320000, "days": 25},
    "ORD-1005": {"item": "키보드", "paid": 129000, "days": 3},
}


# ══════════════════════════════════════════════════════════════════
# 1. 단기 메모리 그래프 — 같은 thread_id 의 대화를 기억한다 (MemorySaver)
# ══════════════════════════════════════════════════════════════════
def build_chat_graph(model, checkpointer):
    from typing import Annotated, TypedDict
    from langchain_core.messages import AnyMessage, SystemMessage
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages

    class ChatState(TypedDict):
        messages: Annotated[list[AnyMessage], add_messages]

    def chat(state: ChatState) -> dict:
        ai = model.invoke([
            SystemMessage(content="당신은 간결한 한국어 비서입니다. 이전 대화 내용을 기억해 답하세요."),
            *state["messages"],
        ])
        return {"messages": [ai]}

    g = StateGraph(ChatState)
    g.add_node("chat", chat)
    g.add_edge(START, "chat")
    g.add_edge("chat", END)
    return g.compile(checkpointer=checkpointer)


# ══════════════════════════════════════════════════════════════════
# 2. 환불 승인 그래프 — interrupt() 로 멈추고 Command(resume=...) 로 재개
# ══════════════════════════════════════════════════════════════════
def build_refund_graph(model, checkpointer):
    from typing import Annotated, TypedDict
    from langchain_core.messages import AIMessage, AnyMessage
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages
    from langgraph.types import interrupt

    class RefundState(TypedDict, total=False):
        messages: Annotated[list[AnyMessage], add_messages]
        order_id: str
        item: str
        amount: int
        decision: str
        note: str
        refund_id: str
        status: str

    def prepare(state: RefundState) -> dict:
        text = " ".join(
            str(m.content) for m in state.get("messages", []) if getattr(m, "type", "") == "human"
        )
        match = re.search(r"ORD-\d+", text)
        order_id = (match.group(0) if match else state.get("order_id", "")).upper()
        order = ORDERS.get(order_id)
        if not order:
            return {"status": "not_found"}
        return {
            "order_id": order_id,
            "item": order["item"],
            "amount": order["paid"],
            "status": "pending_approval",
            "messages": [AIMessage(content=f"주문 {order_id}({order['item']}, {order['paid']:,}원) 환불 승인 요청을 준비했습니다.")],
        }

    def approval(state: RefundState) -> dict:
        # ★ interrupt() 에서 멈춘다. 재개하면 Command(resume=...) 의 값이 answer 로 돌아온다.
        answer = interrupt({
            "type": "approval_request",
            "question": f"주문 {state['order_id']}({state.get('item')}, {state['amount']:,}원)을 환불 접수할까요?",
            "order_id": state["order_id"],
            "amount": state["amount"],
        })
        if isinstance(answer, dict):
            approved = bool(answer.get("approved"))
            note = str(answer.get("note", ""))
        else:
            approved = bool(answer)
            note = ""
        return {
            "decision": "approved" if approved else "rejected",
            "note": note,
            "status": "decided",
        }

    def route_after_approval(state: RefundState) -> str:
        return "execute_refund" if state.get("decision") == "approved" else "cancelled"

    def execute_refund(state: RefundState) -> dict:
        order_id = state["order_id"]
        refund_id = "RF-" + order_id.split("-")[-1]
        notice = model.invoke([
            {"role": "system", "content": "고객에게 환불 접수 완료를 한 문장으로 짧게 안내하세요."},
            {"role": "user", "content": (
                f"주문 {order_id}({state.get('item')}) {state['amount']:,}원 환불 접수 완료. "
                f"환불번호 {refund_id}. 승인 메모: {state.get('note', '')}"
            )},
        ])
        return {"refund_id": refund_id, "status": "completed", "messages": [notice]}

    def cancelled(state: RefundState) -> dict:
        notice = model.invoke([
            {"role": "system", "content": "고객에게 환불 접수를 취소했다고 한 문장으로 짧게 안내하세요."},
            {"role": "user", "content": f"주문 {state['order_id']} 환불 거절. 메모: {state.get('note', '')}"},
        ])
        return {"status": "cancelled", "messages": [notice]}

    g = StateGraph(RefundState)
    g.add_node("prepare", prepare)
    g.add_node("approval", approval)
    g.add_node("execute_refund", execute_refund)
    g.add_node("cancelled", cancelled)
    g.add_edge(START, "prepare")
    g.add_edge("prepare", "approval")
    g.add_conditional_edges(
        "approval", route_after_approval,
        {"execute_refund": "execute_refund", "cancelled": "cancelled"},
    )
    g.add_edge("execute_refund", END)
    g.add_edge("cancelled", END)
    return g.compile(checkpointer=checkpointer)


# ══════════════════════════════════════════════════════════════════
# 3. 데모 실행
# ══════════════════════════════════════════════════════════════════
def run_demo(model) -> int:
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command

    sep = "─" * 72
    print("═" * 72)
    print("  10장 실습 03 — MemorySaver · SqliteSaver · interrupt(HITL) · Time Travel")
    print("═" * 72)

    # ── [A] MemorySaver + thread_id 단기 메모리 ────────────────────
    print("[A] MemorySaver + thread_id — 같은 스레드는 기억, 다른 스레드는 격리")
    chat_app = build_chat_graph(model, MemorySaver())
    cfg_a = {"configurable": {"thread_id": "memory-A"}}
    cfg_b = {"configurable": {"thread_id": "memory-B"}}

    r1 = chat_app.invoke({"messages": [{"role": "user", "content": "제 이름은 최성호이고 주문번호는 ORD-1002 입니다. 기억해 주세요."}]}, cfg_a)
    print("  [thread memory-A · 1턴] AI:", str(r1["messages"][-1].content)[:100])
    r2 = chat_app.invoke({"messages": [{"role": "user", "content": "제 주문번호가 뭐였죠?"}]}, cfg_a)
    print("  [thread memory-A · 2턴] AI:", str(r2["messages"][-1].content)[:100])
    r3 = chat_app.invoke({"messages": [{"role": "user", "content": "제 주문번호가 뭐였죠?"}]}, cfg_b)
    print("  [thread memory-B · 1턴] AI:", str(r3["messages"][-1].content)[:100])
    n_a = len(chat_app.get_state(cfg_a).values["messages"])
    n_b = len(chat_app.get_state(cfg_b).values["messages"])
    print(f"  → 저장된 메시지 수: memory-A={n_a}개(2턴 누적) / memory-B={n_b}개(독립 스레드)")
    print(sep)

    # ── [B] SqliteSaver — 파일에 체크포인트 저장 ──────────────────
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        sqlite_ok = True
    except ImportError:
        sqlite_ok = False

    db_path = Path(tempfile.gettempdir()) / "ai_agent_ch10_checkpoints.sqlite"
    memory_saver = MemorySaver()                    # sqlite 패키지가 없을 때의 대체 저장소
    if sqlite_ok:
        if db_path.exists():
            db_path.unlink()
        print(f"[B] SqliteSaver — 체크포인트 DB 파일: {db_path}")
        saver_ctx = SqliteSaver.from_conn_string(str(db_path))
    else:
        print("[B] langgraph-checkpoint-sqlite 패키지가 없어 MemorySaver 로 대체합니다. (pip install langgraph-checkpoint-sqlite)")
        saver_ctx = None

    def _open_graph():
        if sqlite_ok:
            saver = saver_ctx.__enter__()
            return build_refund_graph(model, saver)
        return build_refund_graph(model, memory_saver)

    def _close():
        if sqlite_ok and saver_ctx is not None:
            saver_ctx.__exit__(None, None, None)

    cfg1 = {"configurable": {"thread_id": "refund-1002"}}
    graph = _open_graph()

    # ── [C] HITL — 승인 요청에서 멈춘다 ───────────────────────────
    print("\n[C] Human-in-the-Loop ① 시작 — 승인 전에는 execute_refund 가 실행되지 않는다")
    out = graph.invoke({"messages": [{"role": "user", "content": "주문 ORD-1002 노트북을 환불하고 싶어요."}]}, cfg1)
    interrupts = out.get("__interrupt__") or []
    payload = interrupts[0].value if interrupts else None
    snap = graph.get_state(cfg1)
    print("  → invoke 결과: __interrupt__ 있음 / next =", snap.next)
    print("  → 승인 요청 payload:", payload)
    print(f"  → 아직 환불 실행 안 됨: status={snap.values.get('status')}, refund_id={snap.values.get('refund_id')}")
    _close()

    # ── [D] 새 연결로 재개 — Command(resume=...) ──────────────────
    print("\n[D] (프로그램 재시작을 가정) SQLite 연결을 새로 열어 같은 thread_id 로 재개")
    saver_ctx = SqliteSaver.from_conn_string(str(db_path)) if sqlite_ok else None
    graph2 = _open_graph()
    snap2 = graph2.get_state(cfg1)
    print("  → 새 연결에서도 대기 상태가 그대로:", snap2.next, "/ status =", snap2.values.get("status"))
    resumed = graph2.invoke(Command(resume={"approved": True, "note": "전화로 본인 확인 완료"}), cfg1)
    print("  → 승인 재개 → status =", resumed.get("status"), "/ refund_id =", resumed.get("refund_id"))
    print("  → 최종 안내(AIMessage):", str(resumed["messages"][-1].content)[:140])
    print("  → 실행 로그:", " | ".join(str(m.content)[:40] for m in resumed["messages"] if getattr(m, "type", "") == "ai"))

    cfg3 = {"configurable": {"thread_id": "refund-1003"}}
    out3 = graph2.invoke({"messages": [{"role": "user", "content": "주문 ORD-1003 모니터도 환불할게요."}]}, cfg3)
    p3 = (out3.get("__interrupt__") or [None])[0]
    print("\n  [거절 경로] 승인 요청:", p3.value if p3 is not None else None)
    rej = graph2.invoke(Command(resume={"approved": False, "note": "고객이 마음 바꿈"}), cfg3)
    print("  → 거절 재개 → status =", rej.get("status"), "/ refund_id =", rej.get("refund_id"))
    print("  → 안내(AIMessage):", str(rej["messages"][-1].content)[:140])
    print(sep)

    # ── [E] Time Travel — 과거 체크포인트로 되감아 다르게 재실행 ──
    print("[E] Time Travel — get_state_history 로 과거 스냅샷을 보고, update_state 로 갈라쳐 재실행")
    cfg5 = {"configurable": {"thread_id": "refund-1005"}}
    graph2.invoke({"messages": [{"role": "user", "content": "주문 ORD-1005 키보드 환불할게요."}]}, cfg5)
    done5 = graph2.invoke(Command(resume={"approved": True, "note": "정상 승인"}), cfg5)
    print("  먼저 정상 승인 실행 → status =", done5.get("status"), "/ refund_id =", done5.get("refund_id"))
    history = list(graph2.get_state_history(cfg5))
    print("  체크포인트 타임라인 (최신이 위):")
    for s in history:
        cid = s.config["configurable"].get("checkpoint_id", "")
        print(f"    step={s.metadata.get('step'):>2}  next={str(s.next):<16} status={str(s.values.get('status')):<16} id=…{cid[-6:]}")
    before_approval = [s for s in history if s.next == ("approval",)]
    if before_approval:
        pre = before_approval[0]
        fork_cfg = graph2.update_state(
            pre.config,
            {"amount": 99000, "item": "키보드(할인가 99,000원)"},
            as_node="prepare",
        )
        forked = graph2.invoke(None, fork_cfg)        # 같은 승인 관문에서 다시 멈춘다
        fint = (forked.get("__interrupt__") or [None])[0]
        print("  되감기(fork) 후 승인 요청:", fint.value if fint is not None else None)
        alt = graph2.invoke(Command(resume={"approved": False, "note": "타임트래블 실험 — 거절로 변경"}), fork_cfg)
        print("  갈라친 타임라인에서 거절 → status =", alt.get("status"), "/ refund_id =", alt.get("refund_id"))
        print("  → 완료 기록은 히스토리에 남아 있고, 포크한 체크포인트가 이 스레드의 새 최신 상태가 됩니다.")
    _close()
    print(sep)
    print("실제 LLM 호출 순서 (이 데모 전체):")
    print("  1) [A] chat.invoke × 3 (memory-A 2턴, memory-B 1턴) — messages 는 thread_id 별로 누적")
    print("  2) [C] invoke → prepare(규칙) → approval(interrupt) : LLM 호출 없이 멈춤, result['__interrupt__'] 반환")
    print("  3) [D] Command(resume={'approved': True}) → approval 재개 → execute_refund 에서 model.invoke 1번 → 최종 AIMessage")
    print("  4) [E] 되감기 후 재개 → cancelled 노드에서 model.invoke 1번")
    return 0


# ══════════════════════════════════════════════════════════════════
# 4. CLI
# ══════════════════════════════════════════════════════════════════
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="10장 03: LangGraph 체크포인터 · HITL · Time Travel")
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
