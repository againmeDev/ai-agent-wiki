#!/usr/bin/env python3
"""6장 실습 — 흐름을 그래프로 그리기 (state_graph_demo.py)

실행:
    python3 state_graph_demo.py

배우는 것
  1. State  : 그래프 전체가 공유하는 '하나의 딕셔너리'. 노드는 State 일부만 바꿔 반환한다.
     - reducer : 키를 합치는 규칙. (예: trace 는 이어 붙이기, messages 는 같은 id 면 교체)
  2. Node   : State 를 받아 '바꿀 부분(부분 update)'만 돌려주는 함수.
  3. Edge   : 고정 이동 (A → B).  Conditional Edge : State 를 보고 다음 노드를 고르는 함수(라우터).
  4. 순환(Cycle) : 에이전트는 '다시 시도'를 위해 그래프를 돌 수 있다. 대신 반드시
     recursion limit(최대 스텝)으로 무한 루프를 막는다.
  5. stream() : 스텝마다 어떤 노드가 실행되고 State 가 어떻게 바뀌었는지 흘려 볼 수 있다.

★ 이 파일의 StateGraph 는 LangGraph 1.x 의 API(StateGraph, START, END, add_edge,
  add_conditional_edges, compile().invoke()/stream(), reducer)를 축소해 똑같은 이름·모양으로 만든 것입니다.
  → 나중에 실제 `from langgraph.graph import StateGraph, START, END` 로 바꿔 끼우면 같은 사고방식으로 쓸 수 있습니다.
★ '의도 분류(classify)' 노드는 실제 LLM(call_llm)이 판단하고, 주문 조회·환불 가능 여부 같은
  조건·계산은 코드가 합니다. (판단이 필요한 곳에만 LLM을 쓰는 것이 실무 패턴)

준비: 루트의 llm_client.py 와 .env 가 있어야 합니다.
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import call_llm, resolve_model, resolve_provider

START = "__start__"
END = "__end__"


def hr(char: str = "─", width: int = 72) -> None:
    print(char * width)


# ══════════════════════════════════════════════════════════════════
# 1. Reducer — State의 한 키를 '어떻게 합칠지' 정하는 함수
# ══════════════════════════════════════════════════════════════════
def append_list(old: list | None, new: Any) -> list:
    """리스트 키에 새 값을 '이어 붙인다'. (LangGraph 의 operator.add / Annotated[list, add] 에 해당)"""
    old_list = list(old or [])
    if isinstance(new, list):
        return old_list + new
    return old_list + [new]


def add_messages(old: list[dict] | None, new: dict | list[dict]) -> list[dict]:
    """대화 메시지 reducer (LangGraph add_messages 축소판).
    - 새 메시지(id 포함)는 뒤에 붙인다.
    - 이미 같은 id 가 있으면 새 내용으로 '교체'한다.
    """
    result = list(old or [])
    items = new if isinstance(new, list) else [new]
    for msg in items:
        msg_id = msg.get("id")
        if msg_id is not None:
            for i, existing in enumerate(result):
                if existing.get("id") == msg_id:
                    result[i] = msg
                    break
            else:
                result.append(msg)
        else:
            result.append(msg)
    return result


# ══════════════════════════════════════════════════════════════════
# 2. 미니 StateGraph — LangGraph StateGraph 의 축소 구현
# ══════════════════════════════════════════════════════════════════
class GraphRecursionError(RuntimeError):
    """최대 스텝(recursion_limit)을 넘어섰다 = 끝나지 않는 순환이 있다."""


class StateGraph:
    def __init__(self, reducers: dict[str, Callable[[Any, Any], Any]] | None = None) -> None:
        self.reducers = reducers or {}
        self.nodes: dict[str, Callable[[dict], dict | None]] = {}
        self.edges: dict[str, str] = {}
        self.conditional_edges: dict[str, tuple[Callable[[dict], str], dict[str, str] | None]] = {}
        self.entry: str | None = None

    def add_node(self, name: str, fn: Callable[[dict], dict | None]) -> "StateGraph":
        if name in self.nodes:
            raise ValueError(f"이미 있는 노드: {name}")
        self.nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph":
        self.edges[src] = dst
        return self

    def add_conditional_edges(self, src: str, router: Callable[[dict], str],
                              mapping: dict[str, str] | None = None) -> "StateGraph":
        """router(state) 가 돌려준 문자열(또는 mapping의 키)을 다음 노드 이름으로 바꿔 준다."""
        self.conditional_edges[src] = (router, mapping)
        return self

    def set_entry_point(self, name: str) -> "StateGraph":
        self.entry = name
        return self

    def compile(self, recursion_limit: int = 25) -> "CompiledGraph":
        if not self.entry or self.entry not in self.nodes:
            raise ValueError("entry point가 없거나 노드가 아닙니다.")
        valid_targets = set(self.nodes) | {END}
        for src, dst in self.edges.items():
            if src != START and src not in self.nodes:
                raise ValueError(f"edge 출발 노드 없음: {src}")
            if dst not in valid_targets:
                raise ValueError(f"edge 도착 노드 없음: {dst}")
        for src, (_, mapping) in self.conditional_edges.items():
            for dst in (mapping or {}).values():
                if dst not in valid_targets:
                    raise ValueError(f"conditional edge 대상 없음: {dst}")
        return CompiledGraph(self, recursion_limit)


class CompiledGraph:
    def __init__(self, graph: StateGraph, recursion_limit: int = 25) -> None:
        self.graph = graph
        self.recursion_limit = recursion_limit

    def _apply_update(self, state: dict, update: dict | None) -> list[str]:
        changed: list[str] = []
        for key, value in (update or {}).items():
            reducer = self.graph.reducers.get(key)
            state[key] = reducer(state.get(key), value) if reducer else value
            changed.append(key)
        return changed

    def _next_node(self, current: str, state: dict) -> str:
        if current in self.graph.conditional_edges:
            router, mapping = self.graph.conditional_edges[current]
            raw = router(state)
            if mapping is not None:
                if raw not in mapping:
                    raise KeyError(f"라우터가 {raw!r} 를 반환했는데 mapping 에 없습니다: {list(mapping)}")
                return mapping[raw]
            return raw
        return self.graph.edges.get(current, END)

    def stream(self, initial_state: dict, recursion_limit: int | None = None):
        """스텝마다 이벤트(dict)를 하나씩 yield 한다."""
        limit = recursion_limit or self.recursion_limit
        state = copy.deepcopy(initial_state)
        current: str = self.graph.entry or ""
        steps = 0
        yield {"type": "start", "node": START, "step": 0, "state": copy.deepcopy(state)}

        while current != END:
            steps += 1
            if steps > limit:
                raise GraphRecursionError(
                    f"최대 스텝({limit})을 초과했습니다 — 순환(cycle)이 끝나지 않습니다. 멈춘 노드: {current}")
            node_fn = self.graph.nodes[current]
            update = node_fn(state)
            changed = self._apply_update(state, update)
            yield {"type": "node", "step": steps, "node": current,
                   "update": copy.deepcopy(update or {}), "changed": changed,
                   "state": copy.deepcopy(state)}
            current = self._next_node(current, state)

        yield {"type": "end", "node": END, "step": steps, "state": copy.deepcopy(state)}

    def invoke(self, initial_state: dict, recursion_limit: int | None = None) -> dict:
        final_state: dict = {}
        for event in self.stream(initial_state, recursion_limit):
            if event["type"] in ("node", "end"):
                final_state = event["state"]
        return final_state


# ══════════════════════════════════════════════════════════════════
# 3. 데모 그래프: "고객 문의 처리" — 분기 + 순환 + 종료
# ══════════════════════════════════════════════════════════════════
ORDERS = {
    "ORD-1002": {"item": "노트북", "paid": 890_000, "days_since_purchase": 5},
    "ORD-1003": {"item": "모니터", "paid": 320_000, "days_since_purchase": 25},
}
REFUND_WINDOW_DAYS = 14

CLASSIFY_SYSTEM_PROMPT = (
    "고객 문의를 아래 세 가지 의도 중 하나로 분류하세요.\n"
    "- refund: 환불, 반품, 취소 요청\n"
    "- tech: 앱·로그인·오류·장애 같은 기술 문제\n"
    "- general: 그 밖의 일반 문의(운영시간, 회사 안내 등)\n"
    "설명 없이 refund, tech, general 중 한 단어만 소문자로 답하세요."
)


# ── 노드들: State 를 받아 '바꿀 부분'만 dict 로 반환 ──────────────
def classify(state: dict) -> dict:
    """LLM이 의도를 분류하는 노드. (판단이 필요한 곳에만 LLM을 쓴다)"""
    resp = call_llm(
        [
            {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
            {"role": "user", "content": state["question"]},
        ],
        temperature=0.0,
        max_tokens=20,
    )
    text = resp.content.strip().lower()
    match = re.search(r"refund|tech|general", text)
    intent = match.group(0) if match else "general"
    return {
        "intent": intent,
        "messages": [{"id": f"classify-{state.get('tries', 0)}", "role": "router", "content": f"의도={intent}"}],
        "trace": [f"classify(LLM) → intent={intent}"],
    }


def check_order(state: dict) -> dict:
    m = re.search(r"ORD-\d+", state["question"])
    oid = m.group(0) if m else None
    order = ORDERS.get(oid) if oid else None
    eligible = bool(order) and order["days_since_purchase"] <= REFUND_WINDOW_DAYS
    if order:
        note = f"{oid}({order['item']}, {order['paid']:,}원, {order['days_since_purchase']}일 경과) → 환불가능={eligible}"
    else:
        note = f"주문번호 없음/미조회({oid}) → 환불가능=False"
    return {"order_id": oid, "order": order, "refund_eligible": eligible, "trace": [f"check_order → {note}"]}


def refund_reply(state: dict) -> dict:
    o = state["order"]
    answer = (f"주문 {state['order_id']}({o['item']}, {o['paid']:,}원)은 구매 후 {o['days_since_purchase']}일로 "
              f"{REFUND_WINDOW_DAYS}일 이내입니다. 환불을 접수했습니다. 영업일 기준 3~5일 안에 결제 수단으로 환불됩니다.")
    return {"answer": answer, "trace": ["refund_reply → 환불 접수 안내"]}


def escalate(state: dict) -> dict:
    if state.get("order"):
        reason = f"{state['order']['days_since_purchase']}일 경과 — 자동 환불 기간({REFUND_WINDOW_DAYS}일) 초과"
    else:
        reason = "주문번호를 확인할 수 없음"
    answer = f"자동 처리 범위를 벗어났습니다({reason}). 상담원에게 이관했으니 영업일 기준 1일 내 연락드리겠습니다."
    return {"answer": answer, "escalated": True, "trace": [f"escalate → 상담원 이관 ({reason})"]}


def tech_diagnose(state: dict) -> dict:
    info = state.get("diagnosis_info") or []
    if not info:
        return {"need_more_info": True, "trace": ["tech_diagnose → 증상 정보 없음 → 추가 질문 필요"]}
    return {"need_more_info": False, "trace": [f"tech_diagnose → 증상 {len(info)}건 확인"]}


def ask_more(state: dict) -> dict:
    """사용자에게 추가 정보를 묻고, 사용자가 답한 상황을 State 에 넣는다 → 다시 tech_diagnose (순환)."""
    return {
        "tries": state.get("tries", 0) + 1,
        "diagnosis_info": ["어제부터 로그인할 때마다 '연결 실패(E-101)' 오류가 뜹니다"],
        "messages": [{"id": f"ask-{state.get('tries', 0) + 1}", "role": "assistant",
                      "content": "어떤 오류 메시지가 언제부터 나타나는지 알려주세요."}],
        "trace": ["ask_more → 사용자에게 추가 질문, 답변 수집(tries+1)"],
    }


def tech_reply(state: dict) -> dict:
    info = state["diagnosis_info"][-1]
    answer = (f"접수된 증상: \"{info}\". 오류 코드 E-101은 로그인 토큰 만료 시 나타납니다. "
              "① 앱을 최신 버전으로 업데이트 → ② 설정 > 캐시 삭제 → ③ 다시 로그인 순서로 시도해 보세요. "
              "계속되면 IT 헬프데스크(내선 1234)로 연락해 주세요.")
    return {"answer": answer, "trace": ["tech_reply → 해결 안내 작성"]}


def general_reply(state: dict) -> dict:
    answer = "문의하신 내용은 일반 안내로 접수되었습니다. 운영시간은 평일 09:00~18:00이며, 자세한 내용은 FAQ를 확인해 주세요."
    return {"answer": answer, "trace": ["general_reply → 일반 안내"]}


# ── 라우터(조건부 엣지의 판단 함수): State 를 보고 다음 노드 이름을 돌려준다 ──
def route_after_classify(state: dict) -> str:
    return state["intent"]  # "refund" | "tech" | "general" → mapping 으로 노드 이름에 연결


def route_after_check_order(state: dict) -> str:
    return "refund_reply" if state.get("refund_eligible") else "escalate"


def route_after_diagnose(state: dict) -> str:
    if state.get("need_more_info") and state.get("tries", 0) < 1:
        return "ask_more"       # 순환: ask_more → tech_diagnose 로 다시 돌아간다
    return "tech_reply"


def build_graph() -> CompiledGraph:
    g = StateGraph(reducers={"messages": add_messages, "trace": append_list})
    g.add_node("classify", classify)
    g.add_node("check_order", check_order)
    g.add_node("refund_reply", refund_reply)
    g.add_node("escalate", escalate)
    g.add_node("tech_diagnose", tech_diagnose)
    g.add_node("ask_more", ask_more)
    g.add_node("tech_reply", tech_reply)
    g.add_node("general_reply", general_reply)

    g.set_entry_point("classify")
    g.add_conditional_edges("classify", route_after_classify,
                            {"refund": "check_order", "tech": "tech_diagnose", "general": "general_reply"})
    g.add_conditional_edges("check_order", route_after_check_order)   # 반환값이 곧 노드 이름
    g.add_conditional_edges("tech_diagnose", route_after_diagnose)

    g.add_edge("refund_reply", END)
    g.add_edge("escalate", END)
    g.add_edge("tech_reply", END)
    g.add_edge("general_reply", END)
    g.add_edge("ask_more", "tech_diagnose")   # ★ 순환 엣지
    return g.compile(recursion_limit=15)


def new_state(question: str) -> dict:
    return {"question": question, "intent": None, "order_id": None, "order": None,
            "refund_eligible": None, "diagnosis_info": [], "need_more_info": None,
            "tries": 0, "answer": None, "escalated": False, "messages": [], "trace": []}


# ══════════════════════════════════════════════════════════════════
# 4. 데모 실행
# ══════════════════════════════════════════════════════════════════
def run_and_print(compiled: CompiledGraph, no: int, question: str) -> dict:
    print()
    hr()
    print(f"  실행 {no}: {question}")
    final_state: dict = {}
    for ev in compiled.stream(new_state(question)):
        if ev["type"] == "node":
            upd = {k: v for k, v in ev["update"].items() if k not in ("trace", "messages")}
            preview = str(upd)
            if len(preview) > 95:
                preview = preview[:92] + "…"
            print(f"  [step {ev['step']}] {ev['node']:<14} 바뀐 키={ev['changed']}")
            if upd:
                print(f"             update: {preview}")
        elif ev["type"] == "end":
            final_state = ev["state"]
            print(f"  [END] 총 {ev['step']}스텝")
    print(f"  답변: {final_state.get('answer')}")
    print(f"  trace({len(final_state.get('trace', []))}):")
    for t in final_state.get("trace", []):
        print(f"    · {t}")
    print(f"  messages 누적: {len(final_state.get('messages', []))}개 (reducer=add_messages)")
    return final_state


def main() -> None:
    print()
    hr("═")
    print("  6장 · 흐름을 그래프로 그리기 — State · Node · Edge · 조건부 Edge · 순환 제어 (MiniGraph)")
    hr("═")
    provider = resolve_provider()
    print(f"사용할 제공자: {provider} (model: {resolve_model(provider)})")

    print("\n[그래프 구조]")
    print("  START → classify ─┬─ refund  → check_order ─┬─ (14일 이내)      → refund_reply → END")
    print("                    │                         └─ (기간 초과/없음) → escalate     → END")
    print("                    ├─ tech    → tech_diagnose ─┬─ (정보 없음) → ask_more ─┐")
    print("                    │                            │  ↑──────────────────────┘ (순환)")
    print("                    │                            └─ (정보 있음) → tech_reply → END")
    print("                    └─ general → general_reply → END")

    compiled = build_graph()

    questions = [
        "주문번호 ORD-1002 노트북을 환불하고 싶어요.",
        "주문번호 ORD-1003 모니터 환불해 주세요. 한 달 넘었어요.",
        "앱에서 로그인 오류가 나요.",
        "영업시간이 언제인가요?",
    ]
    for i, q in enumerate(questions, 1):
        run_and_print(compiled, i, q)

    # ── 순환 제어: 끝나지 않는 그래프는 recursion_limit 에서 멈춘다 ──
    print()
    hr()
    print("  안전장치 — 끝나지 않는 순환은 recursion_limit 에서 GraphRecursionError 로 멈춘다")
    loop_graph = StateGraph(reducers={"log": append_list})
    loop_graph.add_node("think", lambda s: {"log": ["think"]})
    loop_graph.set_entry_point("think")
    loop_graph.add_edge("think", "think")          # 스스로에게 돌아가는 무한 순환
    loop_compiled = loop_graph.compile(recursion_limit=4)
    try:
        loop_compiled.invoke({"log": []})
    except GraphRecursionError as exc:
        print(f"  ⚠ {exc}")

    print()
    hr("═")
    print("  실무 LangGraph 와 비교")
    print("    from langgraph.graph import StateGraph, START, END")
    print("    class State(TypedDict): messages: Annotated[list, add_messages]; intent: str; ...")
    print("    g = StateGraph(State); g.add_node('classify', classify); g.add_edge(START, 'classify')")
    print("    g.add_conditional_edges('classify', route_after_classify, {...}); app = g.compile()")
    print("    app.invoke({'messages': [...]}) / for ev in app.stream(...): ...")
    print("  → 이 파일의 MiniGraph 와 이름·구조가 1:1 로 같습니다.")
    hr("═")


if __name__ == "__main__":
    main()
