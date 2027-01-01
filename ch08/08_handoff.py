"""8장 실습 2 — Hand-off 네트워크 (08_handoff.py)

실행:
    python3 08_handoff.py

준비:
    루트의 llm_client.py 와 .env 를 둔다.

하는 일:
  중앙 관리자 없이, 지금 상대를 가장 잘 아는 작업자가 '다음 작업자'에게 직접 넘긴다.
  triage(접수, LLM 분류) → billing / tech_support / faq → (처리 못 하면) human_agent
  작업자는 두 가지 중 하나를 돌려준다:
    · Reply(text=...)             : "내가 최종 답을 줄 수 있다"
    · Handoff(to=..., reason=...) : "이 일은 저 작업자가 더 잘 안다 — 넘긴다"
"""
from __future__ import annotations

import itertools
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import call_llm, resolve_model, resolve_provider

MAX_HOPS_DEFAULT = 4
_TICKET_SEQ = itertools.count(2041)      # 티켓 번호를 하나씩 올리는 카운터


def hr(char: str = "─", width: int = 72) -> None:
    print(char * width)


# ══════════════════════════════════════════════════════════════════
# 1. 작업자 반환 타입과 상태
# ══════════════════════════════════════════════════════════════════
@dataclass
class Handoff:
    to: str
    reason: str
    update: dict = field(default_factory=dict)


@dataclass
class Reply:
    text: str
    update: dict = field(default_factory=dict)


@dataclass
class HandoffState:
    question: str
    order_id: str | None = None
    tickets: list[dict] = field(default_factory=list)
    handoff_log: list[str] = field(default_factory=list)
    last_reason: str = ""


# ── 업무 데이터 (실제 서비스라면 DB 에서 읽어 온다) ──────────────────
ORDERS = {
    "ORD-1002": {"item": "노트북", "paid": 890_000, "days": 5},     # 금액이 커서 자동 처리 불가
    "ORD-1003": {"item": "모니터", "paid": 320_000, "days": 25},    # 기간 초과
    "ORD-1005": {"item": "키보드", "paid": 129_000, "days": 4},     # 자동 환불 가능
}
REFUND_WINDOW_DAYS = 14
AUTO_REFUND_LIMIT = 500_000

TECH_DB = {
    "E-101": "로그인 토큰이 만료된 오류입니다. 앱을 최신 버전으로 업데이트하고, 설정 > 캐시 삭제 후 다시 로그인해 주세요.",
    "E-202": "결제 모듈 오류입니다. 카드사 점검 시간(매일 23:30~00:10)을 피해서 다시 시도해 주세요.",
}
FAQ_DB = [
    (("운영시간", "몇 시", "영업시간", "상담시간"),
     "고객센터 운영시간은 평일 09:00~18:00(점심 12:00~13:00)이며, 주말·공휴일은 휴무입니다."),
    (("위치", "주소", "어디"), "본사는 서울시 강남구 테헤란로 152, 5층입니다."),
    (("배송", "택배", "며칠"), "일반 배송은 결제 후 2~3 영업일, 제주·도서산간은 1~2일 더 걸립니다."),
]


# ══════════════════════════════════════════════════════════════════
# 2. 작업자 5명 — 각자 (State) → Reply | Handoff
# ══════════════════════════════════════════════════════════════════
TRIAGE_AGENTS = ("billing", "tech_support", "faq", "human_agent")


def triage(st: HandoffState) -> Reply | Handoff:
    """접수 데스크: LLM 이 문의를 읽고 담당자 한 명을 고른다."""
    order_match = re.search(r"ORD-\d+", st.question)
    update = {"order_id": order_match.group(0)} if order_match else {}
    resp = call_llm(
        [
            {"role": "system", "content": (
                "당신은 쇼핑몰 고객센터의 접수 데스크입니다. 고객 문의를 읽고 담당자를 한 명 고르세요.\n"
                "- billing: 환불·반품·취소·결제·청구 문의\n"
                "- tech_support: 오류·에러 코드·앱이 안 되는 문제\n"
                "- faq: 운영시간·위치·주소·배송 기간 같은 일반 안내\n"
                "- human_agent: 위에 맞지 않거나 담당자 연결을 요청하는 경우\n"
                "첫 줄에는 담당자 이름 한 단어만, 둘째 줄에는 고른 이유를 한 줄로 답하세요."
            )},
            {"role": "user", "content": st.question},
        ],
        temperature=0.0,
        max_tokens=60,
    )
    text = resp.content.strip()
    lowered = text.lower()
    first_line = lowered.splitlines()[0] if lowered else ""
    to = next((name for name in TRIAGE_AGENTS if name in first_line), None)
    if to is None:
        to = next((name for name in TRIAGE_AGENTS if name in lowered), "human_agent")
    reason = " / ".join(line.strip() for line in text.splitlines()[1:] if line.strip()) or "접수 데스크 분류"
    return Handoff(to=to, reason=reason, update=update)


def billing(st: HandoffState) -> Reply | Handoff:
    """결제·환불 담당: 자동 처리 범위면 답하고, 금액·기간이 넘으면 상담원에게 넘긴다."""
    if not st.order_id:
        return Handoff(to="human_agent", reason="주문번호가 없어 환불 대상 확인 불가")
    order = ORDERS.get(st.order_id)
    if not order:
        return Handoff(to="human_agent", reason=f"{st.order_id} 주문을 시스템에서 찾지 못함")
    if order["days"] > REFUND_WINDOW_DAYS:
        return Handoff(to="human_agent", reason=f"{order['days']}일 경과 — 환불 기간({REFUND_WINDOW_DAYS}일) 초과")
    if order["paid"] > AUTO_REFUND_LIMIT:
        return Handoff(to="human_agent", reason=f"{order['paid']:,}원 — 자동 환불 한도(50만원) 초과")
    return Reply(
        text=(f"{st.order_id}({order['item']}, {order['paid']:,}원)은 구매 {order['days']}일 차로 환불 기준 이내입니다. "
              f"자동 환불을 접수했습니다. 영업일 기준 3~5일 안에 결제 수단으로 환불됩니다."))


def tech_support(st: HandoffState) -> Reply | Handoff:
    """기술 지원: 아는 오류 코드면 해결법을 주고, 모르는 코드/증상이면 상담원에게 넘긴다."""
    match = re.search(r"E-\d+", st.question)
    code = match.group(0) if match else None
    if code and code in TECH_DB:
        return Reply(text=f"[{code}] {TECH_DB[code]}")
    if code:
        return Handoff(to="human_agent", reason=f"알 수 없는 오류 코드 {code} — 엔지니어 확인 필요")
    return Handoff(to="human_agent", reason="오류 코드 없이 증상만 있어 추가 확인 필요")


def faq(st: HandoffState) -> Reply | Handoff:
    for keywords, answer in FAQ_DB:
        if any(keyword in st.question for keyword in keywords):
            return Reply(text=answer)
    return Handoff(to="human_agent", reason="FAQ 에 없는 질문")


def human_agent(st: HandoffState) -> Reply:
    """마지막 안전망: 상담원이 이어받는다. 티켓을 만들고 LLM 으로 안내 문장을 만든다."""
    ticket_no = f"TKT-{next(_TICKET_SEQ)}"
    ticket = {"id": ticket_no, "question": st.question, "reason": st.last_reason}
    resp = call_llm(
        [
            {"role": "system", "content": (
                "당신은 쇼핑몰 고객센터 상담원입니다. 상담원 연결을 사과하며 "
                "접수번호와 연락 일정을 두 문장 이내로 정중하게 안내하세요."
            )},
            {"role": "user", "content": (
                f"문의: {st.question}\n이관 사유: {st.last_reason}\n"
                f"접수 번호: {ticket_no}\n연락 일정: 영업일 기준 1일 내"
            )},
        ],
        temperature=0.3,
        max_tokens=200,
    )
    return Reply(text=resp.content.strip(), update={"tickets": st.tickets + [ticket]})


AGENTS = {
    "triage": triage,
    "billing": billing,
    "tech_support": tech_support,
    "faq": faq,
    "human_agent": human_agent,
}


# ══════════════════════════════════════════════════════════════════
# 3. 핸드오프 실행기 — 작업자가 넘기면 다음 작업자를 호출한다
# ══════════════════════════════════════════════════════════════════
def run_handoff(question: str, agents: dict | None = None, max_hops: int = MAX_HOPS_DEFAULT,
                verbose: bool = True) -> dict:
    agents = agents or AGENTS
    st = HandoffState(question=question)
    current = "triage"
    path_nodes = [current]
    hops = 0
    if verbose:
        print(f"\n  Q: {question}")
    while hops < max_hops:
        hops += 1
        result = agents[current](st)
        for key, value in (result.update or {}).items():
            setattr(st, key, value)                   # 작업자가 돌려준 update 를 State 에 반영
        if isinstance(result, Reply):
            st.handoff_log.append(f"{current} → (최종 응답)")
            if verbose:
                print(f"    [hop {hops}] {current:<12} ⇒ 최종 응답")
                print(f"    답변: {result.text}")
                print(f"    핸드오프 경로: {' ⇒ '.join(path_nodes + ['완료'])}")
            return {"answered": True, "answer": result.text, "path": st.handoff_log,
                    "path_nodes": path_nodes, "tickets": st.tickets, "hops": hops}
        st.last_reason = result.reason
        st.handoff_log.append(f"{current} → {result.to}")
        path_nodes.append(result.to)
        if verbose:
            print(f"    [hop {hops}] {current:<12} ⇒ {result.to:<12} (사유: {result.reason})")
        current = result.to

    answer = f"핸드오프가 최대 {max_hops}회를 넘어 중단했습니다. 사람 상담원이 확인합니다. (마지막: {current})"
    if verbose:
        print(f"    ⚠ {answer}")
    return {"answered": False, "answer": answer, "path": st.handoff_log,
            "path_nodes": path_nodes, "tickets": st.tickets, "hops": hops}


# ══════════════════════════════════════════════════════════════════
# 4. 실행
# ══════════════════════════════════════════════════════════════════
def main() -> int:
    provider = resolve_provider()
    print()
    hr("═")
    print("  8장 실습 2 · Hand-off 네트워크 — 작업자가 작업자에게 직접 넘긴다 (08_handoff.py)")
    print(f"  사용할 제공자: {provider} (model: {resolve_model(provider)})")
    hr("═")
    print("\n[네트워크 구조]  중앙 관리자 없음 — 작업자가 '내 일이 아니면' 다음 작업자에게 직접 넘긴다")
    print("  문의 ─▶ triage ─┬─ 환불·결제 ─▶ billing ──────┬─▶ Reply (최종 답)")
    print("                  ├─ 기술 오류 ─▶ tech_support ─┤")
    print("                  ├─ 일반 안내 ─▶ faq ──────────┤")
    print("                  └─ 분류 불가 ─▶ human_agent ◀──┘  (마지막 안전망: 티켓 생성)")

    questions = [
        "주문 ORD-1005 키보드 환불하고 싶어요.",
        "주문 ORD-1002 노트북 환불해 주세요.",
        "앱에서 오류 코드 E-101이 나와요.",
        "앱 오류 코드 E-999가 계속 떠요.",
        "고객센터 운영시간이 어떻게 되나요?",
        "담당자 연결해 주세요.",
    ]
    results = []
    for question in questions:
        print()
        hr()
        results.append(run_handoff(question))

    print()
    hr()
    print("[요약] 질문별 핸드오프 경로")
    for result in results:
        print(f"  · {' ⇒ '.join(result['path_nodes'] + ['완료'])}")

    print()
    hr()
    print("[안전장치] A ⇄ B 핑퐁을 일부러 만들면? → max_hops 에서 멈춘다")
    ping = lambda st: Handoff(to="b", reason="B가 더 잘 압니다")
    pong = lambda st: Handoff(to="a", reason="A가 더 잘 압니다")
    run_handoff("무한 핑퐁 테스트", agents={"triage": ping, "a": ping, "b": pong}, max_hops=4)
    print("  ※ triage → a → b → a … 로 4회를 넘기면 중단하고 사람 상담원에게 넘긴다.")

    print()
    hr("═")
    print("  패턴 선택 가이드")
    print("    · Supervisor       : 작업자가 늘어도 흐름이 한 곳에서 보인다. 규제·감사·비용 통제에 유리하다. (08_supervisor.py)")
    print("    · Hand-off 네트워크 : 작업자가 자기 전문 영역만 알고 직접 넘긴다. 분기가 많은 고객 응대에 자연스럽다.")
    print("    · 공통 안전장치    : 최대 스텝/핸드오프 횟수 제한, 모든 핸드오프 사유 기록, 사람에게 가는 마지막 안전망.")
    print("    · 실제 LangGraph   : 노드가 from langgraph.types import Command 를 반환하고,")
    print("                         supervisor 는 model.with_structured_output 으로 다음 작업자를 고른다. (10장 05)")
    hr("═")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
