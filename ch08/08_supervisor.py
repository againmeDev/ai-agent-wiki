"""8장 실습 1 — Supervisor + Subgraph + 검토 반복 (08_supervisor.py)

실행:
    python3 08_supervisor.py

준비:
    루트의 llm_client.py 와 .env 를 둔다.

하는 일:
  supervisor(팀 관리자)가 '다음에 누가 일할지'를 LLM 으로 정하고,
  researcher(조사 — 안에 작은 그래프 search→summarize) · writer(초안) · reviewer(규칙 검토)가
  일을 마치면 Command(goto="supervisor") 로 돌아온다.
  reviewer 가 반려하면 피드백을 들고 writer 가 다시 쓴다.
"""
from __future__ import annotations

import copy
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import call_llm, resolve_model, resolve_provider

END = "__end__"


def hr(char: str = "─", width: int = 72) -> None:
    print(char * width)


def append_list(old: list | None, new: Any) -> list:
    old_list = list(old or [])
    return old_list + (list(new) if isinstance(new, list) else [new])


# ══════════════════════════════════════════════════════════════════
# 1. Command 와 MiniGraph — LangGraph 의 Command(goto=, update=) 를 흉내 낸 작은 실행기
# ══════════════════════════════════════════════════════════════════
@dataclass
class Command:
    goto: str                                     # 다음에 실행할 노드 이름 (또는 END)
    update: dict = field(default_factory=dict)    # State 에 반영할 부분 업데이트


class MiniGraph:
    def __init__(self, entry: str, reducers: dict[str, Callable] | None = None,
                 max_steps: int = 20, name: str = "graph") -> None:
        self.entry = entry
        self.reducers = reducers or {}
        self.max_steps = max_steps
        self.name = name
        self.nodes: dict[str, Callable[[dict], Any]] = {}
        self.edges: dict[str, str] = {}

    def add_node(self, name: str, fn: Callable[[dict], Any]) -> "MiniGraph":
        self.nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> "MiniGraph":
        self.edges[src] = dst
        return self

    def _apply(self, state: dict, update: dict | None) -> None:
        for key, value in (update or {}).items():
            reducer = self.reducers.get(key)
            state[key] = reducer(state.get(key), value) if reducer else value

    def invoke(self, initial: dict, verbose: bool = True, indent: str = "") -> dict:
        state = copy.deepcopy(initial)
        current = self.entry
        steps = 0
        trace: list[dict] = []
        while current != END:
            steps += 1
            if steps > self.max_steps:
                raise RuntimeError(f"[{self.name}] 최대 스텝({self.max_steps}) 초과 — 순환이 끝나지 않습니다.")
            result = self.nodes[current](state)
            if isinstance(result, Command):
                update, goto = result.update, result.goto
            elif result is None:
                update, goto = {}, END
            else:
                update, goto = result, self.edges.get(current, END)
            self._apply(state, update)
            trace.append({"step": steps, "node": current, "goto": goto})
            if verbose:
                keys = [k for k in (update or {}) if k not in ("history", "trace")]
                preview = ""
                if keys:
                    text = " ".join(f"{k}={_short(update[k])}" for k in keys)
                    preview = "  update: " + (text if len(text) <= 76 else text[:74] + "…")
                print(f"{indent}  [step {steps}] {current:<12} → {goto:<12}{preview}")
            current = goto
        state["_trace"] = trace
        return state


def _short(value: Any) -> str:
    if isinstance(value, str):
        text = value.replace("\n", " ")
        return f"'{text[:34]}…'" if len(text) > 35 else f"'{text}'"
    if isinstance(value, list):
        text = f"list[{len(value)}] {value[:2]}"
        return text if len(text) <= 44 else text[:42] + "…]"
    return str(value)


# ══════════════════════════════════════════════════════════════════
# 2. Subgraph — 조사 파이프라인 (search → summarize)
# ══════════════════════════════════════════════════════════════════
KNOWLEDGE: list[tuple[str, str]] = [
    ("RAG", "RAG(검색 증강 생성)는 질문과 관련된 문서를 먼저 검색해 프롬프트에 근거로 넣은 뒤 답을 만드는 패턴이다."),
    ("도구 호출", "도구 호출(tool calling)은 LLM 이 도구 이름과 인자를 JSON 으로 제안하고, 우리 코드가 검증해 실행한 뒤 결과를 돌려주는 구조다."),
    ("ReAct", "ReAct 는 생각(Thought) → 행동(Action) → 관찰(Observation) 을 반복하며 답을 찾는 사고-행동 패턴이다."),
    ("메모리", "체크포인터는 thread_id 별로 State 스냅샷을 저장해 승인 후 재개(HITL)와 Time Travel 을 가능하게 한다."),
    ("Supervisor", "Supervisor 패턴은 중앙 관리자 노드가 Command(goto=...) 로 다음 작업자를 고르는 멀티 에이전트 구조다."),
]


def sub_search(state: dict) -> dict:
    query = state.get("query", "")
    terms = [term for term in re.split(r"\s+", query) if len(term) >= 2]
    hits = [f"{key}: {text}" for key, text in KNOWLEDGE
            if any(term.lower() in (key + " " + text).lower() for term in terms)]
    if not hits:
        hits = [f"{key}: {text}" for key, text in KNOWLEDGE[:3]]
    return {"raw": hits}


def sub_summarize(state: dict) -> dict:
    resp = call_llm(
        [
            {"role": "system", "content": "검색 스니펫을 한국어 세 줄 이내의 조사 노트로 요약하세요. 각 줄은 '- ' 로 시작하세요."},
            {"role": "user", "content": "\n".join(state.get("raw", []))},
        ],
        temperature=0.2,
        max_tokens=300,
    )
    return {"notes": [resp.content.strip()]}


def build_research_subgraph() -> MiniGraph:
    """researcher 노드 안에서 실행하는 작은 그래프: search → summarize"""
    sub = MiniGraph(entry="search", reducers={"raw": append_list, "notes": append_list},
                    max_steps=5, name="research_pipeline")
    sub.add_node("search", sub_search).add_node("summarize", sub_summarize)
    sub.add_edge("search", "summarize")       # summarize 다음은 기본값 END
    return sub


# ══════════════════════════════════════════════════════════════════
# 3. Supervisor 와 작업자 3명
# ══════════════════════════════════════════════════════════════════
REQUIRED_SECTIONS = ["핵심 개념", "ReAct", "도구 호출", "실습 예제"]
MIN_DRAFT_LEN = 400


def rule_next(state: dict) -> str:
    """LLM 답이 애매할 때 쓰는 안전 규칙 — State 만 보면 정답이 정해져 있다."""
    if not state.get("research_notes"):
        return "researcher"
    if state.get("feedback") or not state.get("draft"):
        return "writer"
    if not state.get("reviewed"):
        return "reviewer"
    return "finish"


def choose_next_with_llm(state: dict) -> str:
    """supervisor 의 판단 — 다음에 일할 사람 한 명을 LLM 에게 묻는다."""
    resp = call_llm(
        [
            {"role": "system", "content": (
                "당신은 팀 관리자(Supervisor)입니다. 지금 상태를 보고 다음에 일할 사람을 한 명 고르세요.\n"
                "- 조사 노트가 비어 있으면 researcher\n"
                "- 조사 노트는 있고 초안이 없거나 검토자 피드백이 남아 있으면 writer\n"
                "- 초안은 있고 아직 검토하지 않았으면 reviewer\n"
                "- 검토를 마쳤으면 FINISH\n"
                "반드시 researcher, writer, reviewer, FINISH 중 한 단어만 답하세요."
            )},
            {"role": "user", "content": (
                f"조사 노트: {'있음' if state.get('research_notes') else '없음'}\n"
                f"초안: {'있음' if state.get('draft') else '없음'}\n"
                f"검토자 피드백: {state.get('feedback') or '없음'}\n"
                f"검토 완료: {bool(state.get('reviewed'))} / 승인됨: {bool(state.get('approved'))}\n"
                f"반복 횟수: {state.get('iterations', 0)}"
            )},
        ],
        temperature=0.0,
        max_tokens=10,
    )
    answer = resp.content.strip().lower()
    for name in ("researcher", "writer", "reviewer", "finish"):
        if name in answer:
            return name
    return rule_next(state)


def supervisor(state: dict) -> Command:
    """중앙 관리자: 지금 State 를 보고 '다음에 누구를 부를지'만 결정한다."""
    iterations = state.get("iterations", 0) + 1
    if iterations > 8:                         # 안전장치: 너무 오래 핑퐁하면 강제 종료
        return Command(goto=END, update={"iterations": iterations, "next": "FINISH",
                                         "history": ["supervisor → FINISH (반복 상한 초과)"]})
    chosen = choose_next_with_llm(state)
    if chosen not in ("researcher", "writer", "reviewer", "finish"):
        chosen = rule_next(state)
    goto = END if chosen == "finish" else chosen
    label = "FINISH" if chosen == "finish" else chosen
    print(f"      supervisor 결정: {label}")
    return Command(goto=goto, update={"next": label, "iterations": iterations,
                                      "history": [f"supervisor → {label}"]})


def researcher(state: dict) -> Command:
    """조사 작업자: 안에 있는 Subgraph(search → summarize)를 실행해 노트를 만든다."""
    sub = build_research_subgraph()
    print("    ↳ [subgraph research_pipeline] 실행")
    out = sub.invoke({"query": state["topic"], "raw": [], "notes": []}, verbose=True, indent="    ")
    notes = "\n".join(out.get("notes", []))
    return Command(goto="supervisor",
                   update={"research_notes": notes,
                           "history": [f"researcher → 서브그래프 실행, 노트 {len(notes)}자"]})


def writer(state: dict) -> Command:
    """작성 작업자: 조사 노트와 (있으면) 검토자 피드백을 반영해 초안을 쓴다."""
    version = state.get("draft_version", 0) + 1
    feedback = state.get("feedback") or "없음"
    resp = call_llm(
        [
            {"role": "system", "content": (
                "당신은 강의 자료를 쓰는 작성자입니다. 아래 네 항목을 번호 목록으로 쓰세요.\n"
                "1. 핵심 개념\n2. ReAct 루프\n3. 도구 호출\n4. 실습 예제\n"
                "형식은 `번호. 항목 제목 — 내용` 입니다. 처음 작성할 때는 항목마다 한 문장으로 간단히 쓰고, "
                "검토자 피드백이 있으면 그 지시를 최우선으로 따라 다시 쓰세요."
            )},
            {"role": "user", "content": (
                f"주제: {state['topic']}\n\n조사 노트:\n{state.get('research_notes', '')}\n\n"
                f"검토자 피드백: {feedback}"
            )},
        ],
        temperature=0.3,
        max_tokens=800,
    )
    draft = resp.content.strip()
    return Command(goto="supervisor",
                   update={"draft": draft, "draft_version": version, "feedback": "", "reviewed": False,
                           "history": [f"writer → 초안 v{version} 작성 ({len(draft)}자)"]})


def _section_titles(draft: str) -> list[str]:
    """초안의 '번호 붙은 항목 제목'만 뽑는다 (참고 문구 안의 단어는 세지 않는다)."""
    titles: list[str] = []
    for line in draft.splitlines():
        cleaned = line.replace("**", "").strip()
        match = re.match(r"^(?:#+\s*)?\d+[.)]\s*(.+?)\s*(?:—|–|-|:|：)", cleaned)
        if match:
            titles.append(match.group(1).strip())
    return titles


def reviewer(state: dict) -> Command:
    """검토 작업자(규칙 기반): 필수 항목 4개와 최소 분량을 확인해 승인 또는 반려한다."""
    draft = state.get("draft") or ""
    titles = _section_titles(draft)
    missing = [kw for kw in REQUIRED_SECTIONS if not any(kw in title for title in titles)]
    reasons: list[str] = []
    if missing:
        reasons.append("필수 항목 누락: " + ", ".join(missing))
    if len(draft) < MIN_DRAFT_LEN:
        reasons.append(f"분량 부족({len(draft)}자 < {MIN_DRAFT_LEN}자)")
    if reasons:
        feedback = " / ".join(reasons) + " → 항목마다 두세 문장으로 풀어 다시 써 주세요."
        return Command(goto="supervisor",
                       update={"reviewed": True, "approved": False, "feedback": feedback,
                               "history": [f"reviewer → 반려: {feedback}"]})
    return Command(goto="supervisor",
                   update={"reviewed": True, "approved": True, "feedback": "",
                           "history": [f"reviewer → 승인 ({len(draft)}자, 필수 항목 "
                                       f"{len(REQUIRED_SECTIONS)}/{len(REQUIRED_SECTIONS)})"]})


def build_supervisor_graph() -> MiniGraph:
    g = MiniGraph(entry="supervisor", reducers={"history": append_list}, max_steps=20, name="supervisor_graph")
    g.add_node("supervisor", supervisor)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_node("reviewer", reviewer)
    return g


# ══════════════════════════════════════════════════════════════════
# 4. 실행
# ══════════════════════════════════════════════════════════════════
def main() -> int:
    provider = resolve_provider()
    print()
    hr("═")
    print("  8장 실습 1 · Supervisor + Subgraph + 검토 반복 (08_supervisor.py)")
    print(f"  사용할 제공자: {provider} (model: {resolve_model(provider)})")
    hr("═")
    print("\n[Supervisor 패턴 구조]")
    print("              ┌──────────────▶ supervisor ◀───────────────┐")
    print("              │                  │  │  │                    │")
    print("              │        ┌─────────┘  │  └────────┐           │")
    print("              │        ▼            ▼           ▼           │")
    print("              │   researcher     writer     reviewer        │")
    print("              │   (subgraph:    (초안 작성)  (규칙 검토)   │")
    print("              │  search→summarize)                          │")
    print("              └──── Command(goto='supervisor') ────────────┘")
    print("  규칙: 작업자는 서로를 직접 부르지 않고, 일이 끝나면 항상 supervisor 로 돌아온다.")

    g = build_supervisor_graph()
    initial = {
        "topic": "AI 에이전트의 RAG 패턴",
        "research_notes": "", "draft": "", "draft_version": 0,
        "feedback": "", "reviewed": False, "approved": False,
        "iterations": 0, "next": "", "history": [],
    }
    print("\n[실행]  모든 노드는 Command(goto=..., update=...) 를 돌려준다")
    final = g.invoke(initial)

    print("\n[실행 후 State 요약]")
    print(f"  · 승인 여부        : approved={final['approved']} / reviewed={final['reviewed']}")
    print(f"  · 초안 버전        : v{final['draft_version']}  (2 이상이면 반려 후 다시 쓴 것)")
    print(f"  · 조사 노트 글자 수: {len(final['research_notes'])}자")
    print(f"  · 총 스텝          : {len(final['_trace'])}")
    print("  · supervisor 가 본 history:")
    for item in final["history"]:
        text = item if len(item) <= 92 else item[:90] + "…"
        print(f"      · {text}")

    print("\n[최종 결과물 — reviewer 를 통과한 강의 개요]")
    for line in (final["draft"] or "").splitlines():
        print(f"    {line}")

    print()
    hr("═")
    print("  정리 — Supervisor 패턴")
    print("    ✔ 장점: 흐름이 supervisor 한 곳에 모여 디버깅·기록·권한 통제가 쉽고, 작업자 추가가 간단하다.")
    print("    ✔ 단점: 모든 결정이 supervisor 를 거쳐 LLM 호출과 지연이 늘고, 관리자 판단이 병목이 된다.")
    print("    · 실제 LangGraph: 노드가 from langgraph.types import Command 를 반환하고,")
    print("      supervisor 는 model.with_structured_output(Route) 로 다음 작업자를 고른다. (10장 05)")
    hr("═")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
