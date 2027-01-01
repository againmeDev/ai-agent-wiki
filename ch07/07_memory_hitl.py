"""7장 실습 — 기억하기와 사람 확인 (07_memory_hitl.py)

실행:
    python3 07_memory_hitl.py

준비:
    루트의 llm_client.py 와 .env 를 둔다.

하는 일:
  A. 단기 메모리 — 최근 3턴만 남기고, 밀려난 턴은 LLM 으로 요약해 한 덩어리로 접는다
  B. 장기 메모리 — 세션이 끝나도 남는 사실을 JSON 파일에 저장한다
  C. 체크포인트 — 단계(step)마다 State 스냅샷을 SQLite 에 저장한다
  D. Human-in-the-Loop — 환불 실행 노드 앞에서 멈추고, 사람의 승인 뒤에만 실행한다
  E. Time Travel — 저장된 과거 체크포인트로 되감아 다른 선택을 해 본다
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import call_llm, resolve_model, resolve_provider

END = "__end__"
START_NODE = "__start__"


def hr(char: str = "─", width: int = 72) -> None:
    print(char * width)


def now_str() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


# ══════════════════════════════════════════════════════════════════
# A. 단기 메모리 — 최근 N턴만 남기고, 밀려난 턴은 LLM 이 요약해 접는다
# ══════════════════════════════════════════════════════════════════
class ShortTermMemory:
    """최근 max_turns 턴만 그대로 들고, 밀려난 턴은 요약 한 덩어리로 접는다."""

    def __init__(self, max_turns: int = 3) -> None:
        self.max_turns = max_turns
        self.turns: list[tuple[str, str]] = []      # 최근 대화 (사용자, 도우미)
        self.summary: str = ""                       # 접어 둔 오래된 대화의 요약
        self.compacted = 0                           # 지금까지 요약으로 접은 턴 수

    @staticmethod
    def _summarize(prev_summary: str, dropped: list[tuple[str, str]]) -> str:
        """이전 요약 + 새로 밀려난 대화 → 짧은 요약 하나 (LLM 호출 1번)."""
        lines = [f"사용자: {user}\n도우미: {assistant}" for user, assistant in dropped]
        resp = call_llm(
            [
                {"role": "system", "content": (
                    "당신은 대화 기록을 압축하는 비서입니다. "
                    "이전 요약과 새로 밀려난 대화를 합쳐, 꼭 필요한 사실(주문번호·금액·약속)만 남긴 "
                    "두 문장 이내의 한국어 요약으로 다시 써 주세요."
                )},
                {"role": "user", "content": (
                    f"[이전 요약]\n{prev_summary or '(없음)'}\n\n"
                    "[밀려난 대화]\n" + "\n\n".join(lines)
                )},
            ],
            temperature=0.2,
            max_tokens=200,
        )
        return resp.content.strip()

    def add_turn(self, user: str, assistant: str) -> None:
        self.turns.append((user, assistant))
        dropped: list[tuple[str, str]] = []
        while len(self.turns) > self.max_turns:
            dropped.append(self.turns.pop(0))      # 가장 오래된 턴이 밀려난다
        if dropped:
            self.summary = self._summarize(self.summary, dropped)
            self.compacted += len(dropped)

    def to_messages(self) -> list[dict]:
        """LLM 에 실제로 보낼 메시지 목록: [요약(system)] + 최근 턴들."""
        messages: list[dict] = []
        if self.summary:
            messages.append({"role": "system", "content": "이전 대화 요약: " + self.summary})
        for user, assistant in self.turns:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": assistant})
        return messages


# ══════════════════════════════════════════════════════════════════
# B. 장기 메모리 — JSON 파일에 '사실(fact)'을 저장, 세션이 바뀌어도 유지
# ══════════════════════════════════════════════════════════════════
WORD_RE = re.compile(r"[가-힣a-zA-Z0-9]+")


def _tokens(text: str) -> set[str]:
    """검색용 토큰: 단어 + 한글 음절 2-gram."""
    out: set[str] = set()
    for word in WORD_RE.findall(text.lower()):
        out.add(word)
        if len(word) >= 2 and re.search(r"[가-힣]", word):
            out.update(word[i:i + 2] for i in range(len(word) - 1))
    return out


class LongTermMemory:
    """facts = {"이름": "최성호", ...} 를 JSON 파일에 저장해 세션 밖에서도 남긴다."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.facts: dict[str, str] = {}
        if path.is_file():
            self.facts = json.loads(path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.facts, ensure_ascii=False, indent=2), encoding="utf-8")

    def remember(self, key: str, value: str) -> None:
        self.facts[key] = value
        self._save()

    def recall(self, key: str) -> str | None:
        return self.facts.get(key)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, str, float]]:
        """질문 → 관련 fact 를 토큰 겹침 점수로 찾는다."""
        q = _tokens(query)
        scored: list[tuple[str, str, float]] = []
        for key, value in self.facts.items():
            fact_tokens = _tokens(key + " " + value)
            score = len(q & fact_tokens) / (len(fact_tokens) + 1)
            if score > 0:
                scored.append((key, value, round(score, 3)))
        scored.sort(key=lambda item: -item[2])
        return scored[:top_k]


FACT_PATTERNS: list[tuple[str, str]] = [
    ("이름", r"(?:제|내)\s*이름은\s*([가-힣A-Za-z]+?)(?=이고|이며|입니다|이에요|예요|[,\s.])"),
    ("직업", r"(?:저는|나는)\s*([가-힣A-Za-z+#]+)\s*개발자"),
    ("노트북", r"(?:제|내)\s*노트북은\s*([^.]+?)(?:입니다|이에요|예요|[.])"),
    ("주문번호", r"주문번호는\s*(ORD-\d+)"),
]


def extract_facts(text: str) -> list[tuple[str, str]]:
    """규칙 기반 사실 추출. (LLM 구조화 출력으로 바꾸고 싶다면 2장 참고)"""
    found: list[tuple[str, str]] = []
    for key, pattern in FACT_PATTERNS:
        match = re.search(pattern, text)
        if match:
            value = match.group(1).strip()
            if key == "직업":
                value = value + " 개발자"
            found.append((key, value))
    return found


# ══════════════════════════════════════════════════════════════════
# C. SQLite 체크포인터 — 스레드별 '단계(step)'마다 State 스냅샷 저장
# ══════════════════════════════════════════════════════════════════
class SqliteCheckpointer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.conn = sqlite3.connect(str(path))
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS checkpoints (
                   thread_id  TEXT    NOT NULL,
                   step       INTEGER NOT NULL,
                   node       TEXT    NOT NULL,
                   created_at TEXT    NOT NULL,
                   state      TEXT    NOT NULL,
                   PRIMARY KEY (thread_id, step))"""
        )
        self.conn.commit()

    def put(self, thread_id: str, step: int, node: str, state: dict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO checkpoints(thread_id, step, node, created_at, state) VALUES (?,?,?,?,?)",
            (thread_id, step, node, now_str(), json.dumps(state, ensure_ascii=False)),
        )
        self.conn.commit()

    def get(self, thread_id: str, step: int) -> dict | None:
        row = self.conn.execute(
            "SELECT thread_id, step, node, created_at, state FROM checkpoints WHERE thread_id=? AND step=?",
            (thread_id, step)).fetchone()
        if not row:
            return None
        return {"thread_id": row[0], "step": row[1], "node": row[2], "created_at": row[3],
                "state": json.loads(row[4])}

    def latest(self, thread_id: str) -> tuple[int, dict] | None:
        row = self.conn.execute(
            "SELECT step, state FROM checkpoints WHERE thread_id=? ORDER BY step DESC LIMIT 1",
            (thread_id,)).fetchone()
        if not row:
            return None
        return row[0], json.loads(row[1])

    def history(self, thread_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT step, node, created_at, state FROM checkpoints WHERE thread_id=? ORDER BY step",
            (thread_id,)).fetchall()
        return [{"step": r[0], "node": r[1], "created_at": r[2], "state": json.loads(r[3])} for r in rows]

    def close(self) -> None:
        self.conn.close()


# ══════════════════════════════════════════════════════════════════
# D·E. HITL 워크플로 — 승인(interrupt_before) + 재개(resume) + 되감기(fork)
# ══════════════════════════════════════════════════════════════════
ORDER_DB = {
    "ORD-1002": {"item": "노트북", "amount": 890_000},
    "ORD-1003": {"item": "모니터", "amount": 320_000},
    "ORD-1005": {"item": "기계식 키보드", "amount": 129_000},
}


def _node_prepare_refund(state: dict) -> None:
    order = ORDER_DB[state["order_id"]]
    state["item"] = order["item"]
    state["amount"] = order["amount"]
    state["approval_request"] = f"주문 {state['order_id']}({order['item']}) {order['amount']:,}원을 환불할까요?"
    state["next_node"] = "request_approval"
    state["log"].append("prepare_refund: 주문·환불 금액 확인")


def _node_request_approval(state: dict) -> None:
    state["log"].append("request_approval: 승인 요청 생성 → execute_refund 앞에서 멈춤(interrupt_before)")
    state["next_node"] = "execute_refund"


def _node_execute_refund(state: dict) -> None:
    # ★ 돈이 나가는 '부수 효과'가 있는 노드. 승인(approved=True) 없이는 절대 실행되지 않는다.
    if state.get("approved") is not True:
        raise RuntimeError("승인 없이 execute_refund 를 실행할 수 없습니다.")
    state["refund_id"] = "RF-" + state["order_id"].split("-")[1]
    state["log"].append(f"execute_refund: {state['amount']:,}원 환불 실행 (환불번호 {state['refund_id']})")
    state["next_node"] = "notify"


def _node_notify(state: dict) -> None:
    """승인이든 거절이든, 그 결과를 고객에게 알릴 문장을 LLM 으로 만든다."""
    if state.get("approved"):
        state["status"] = "completed"
        instruction = (
            "환불 접수가 완료되었음을 고객에게 정중하게 두 문장 이내로 안내하세요. "
            "주문번호, 상품, 금액, 환불번호를 꼭 넣으세요."
        )
        facts = (f"주문 {state['order_id']} / 상품 {state['item']} / 환불 금액 {state['amount']:,}원 / "
                 f"환불번호 {state['refund_id']} / 처리 상태: 승인 완료")
    else:
        state["status"] = "rejected"
        instruction = (
            "환불 요청이 거절되었음을 고객에게 두 문장 이내로 안내하세요. "
            "주문번호를 넣고, 담당자가 다시 검토한다고 안내하세요."
        )
        facts = f"주문 {state['order_id']} / 상품 {state['item']} / 처리 상태: 승인 거절"
    resp = call_llm(
        [
            {"role": "system", "content": "당신은 쇼핑몰 고객 지원 상담원입니다."},
            {"role": "user", "content": f"[안내 지침]\n{instruction}\n\n[사실]\n{facts}"},
        ],
        temperature=0.3,
        max_tokens=200,
    )
    state["final_message"] = resp.content.strip()
    state["next_node"] = END
    state["log"].append(f"notify: 고객 안내 ({state['status']})")


NODE_FUNCS = {
    "prepare_refund": _node_prepare_refund,
    "request_approval": _node_request_approval,
    "execute_refund": _node_execute_refund,
    "notify": _node_notify,
}


class RefundWorkflow:
    def __init__(self, checkpointer: SqliteCheckpointer,
                 interrupt_before: tuple[str, ...] = ("execute_refund",)) -> None:
        self.cp = checkpointer
        self.interrupt_before = set(interrupt_before)

    def _advance(self, state: dict, step: int, allow_once: str | None = None) -> tuple[dict, int]:
        """state['next_node'] 부터 실행하다가 END 또는 interrupt_before 에서 멈춘다.
        allow_once: 방금 사람의 승인으로 재개된 노드는 인터럽트 검사를 한 번 통과시킨다."""
        tid = state["thread_id"]
        first = True
        while True:
            nxt = state["next_node"]
            if nxt == END:
                if state["status"] not in ("completed", "rejected"):
                    state["status"] = "completed"
                step += 1
                self.cp.put(tid, step, END, state)
                return state, step
            if nxt in self.interrupt_before and not (first and allow_once == nxt):
                state["status"] = "interrupted"
                state["pending_node"] = nxt
                step += 1
                self.cp.put(tid, step, f"⏸ interrupt_before:{nxt}", state)
                return state, step
            NODE_FUNCS[nxt](state)
            first = False
            step += 1
            self.cp.put(tid, step, nxt, state)

    def start(self, thread_id: str, order_id: str) -> tuple[dict, int]:
        if order_id not in ORDER_DB:
            raise ValueError(f"알 수 없는 주문: {order_id}")
        state = {
            "thread_id": thread_id, "order_id": order_id, "item": None, "amount": None,
            "status": "running", "approved": None, "pending_node": None, "refund_id": None,
            "next_node": "prepare_refund", "approval_request": None, "final_message": None, "log": [],
        }
        self.cp.put(thread_id, 0, START_NODE, state)
        return self._advance(state, 0)

    def resume(self, thread_id: str, approve: bool) -> tuple[dict, int]:
        latest = self.cp.latest(thread_id)
        if latest is None:
            raise RuntimeError(f"스레드 {thread_id} 의 체크포인트가 없습니다.")
        step, state = latest
        if state.get("status") != "interrupted":
            raise RuntimeError(f"스레드 {thread_id} 는 승인 대기 상태가 아닙니다 (status={state.get('status')}).")
        state["approved"] = bool(approve)
        state["status"] = "running"
        next_node = state["pending_node"] if approve else "notify"
        allow_once = state["pending_node"] if approve else None
        state["next_node"] = next_node
        state["pending_node"] = None
        state["log"].append(f"resume: 사람의 결정 = {'승인' if approve else '거절'}")
        return self._advance(state, step, allow_once=allow_once)

    def fork(self, thread_id: str, from_step: int, new_thread_id: str) -> dict:
        """Time Travel: 과거 체크포인트 시점으로 되감아 새 스레드로 분기한다."""
        rec = self.cp.get(thread_id, from_step)
        if rec is None:
            raise RuntimeError(f"{thread_id} 의 step {from_step} 체크포인트가 없습니다.")
        state = rec["state"]
        state["thread_id"] = new_thread_id
        state["log"].append(f"fork: {thread_id}@{from_step} 에서 되감아 새 스레드 {new_thread_id} 시작")
        self.cp.put(new_thread_id, from_step, f"forked_from:{thread_id}@{from_step}", state)
        return state


# ══════════════════════════════════════════════════════════════════
# 실행
# ══════════════════════════════════════════════════════════════════
def print_history(cp: SqliteCheckpointer, thread_id: str) -> None:
    print(f"  체크포인트 타임라인 [{thread_id}]")
    print("    step  node                              status        created")
    for h in cp.history(thread_id):
        print(f"    {h['step']:>3}   {h['node']:<33} {h['state'].get('status', ''):<13} {h['created_at']}")


def main() -> int:
    provider = resolve_provider()
    print()
    hr("═")
    print("  7장 실습 · 기억하기(단기·장기) · 체크포인트 · 사람 확인(HITL) · 되감기(Time Travel)")
    print(f"  사용할 제공자: {provider} (model: {resolve_model(provider)})")
    hr("═")

    # ── A. 단기 메모리 ─────────────────────────────────────────
    print("\n[A] 단기 메모리 — 최근 3턴만 남기고, 밀려난 턴은 LLM 이 요약해 한 덩어리로 접는다")
    stm = ShortTermMemory(max_turns=3)
    demo_turns = [
        ("안녕하세요, 노트북 환불 문의드려요.", "안녕하세요. 주문번호를 알려주세요."),
        ("주문번호는 ORD-1002 입니다.", "ORD-1002 노트북, 890,000원 맞으시죠?"),
        ("네 맞아요. 5일 전에 받았어요.", "수령 5일 차라 14일 이내로 환불 가능합니다."),
        ("환불은 얼마나 걸리나요?", "영업일 기준 3~5일 안에 결제 수단으로 처리됩니다."),
        ("문자로도 알려주실 수 있나요?", "네, 처리 완료 시 등록된 번호로 문자를 보내드립니다."),
        ("감사합니다. 그럼 진행해 주세요.", "환불 접수를 도와드리겠습니다."),
    ]
    for i, (user, assistant) in enumerate(demo_turns, 1):
        stm.add_turn(user, assistant)
        print(f"  턴 {i} 추가 → 보관 중인 최근 턴 {len(stm.turns)}개, 접은 턴 {stm.compacted}개")
    print(f"\n  · LLM 이 만든 요약: {stm.summary}")
    print("  · LLM 에 보낼 메시지(to_messages):")
    for message in stm.to_messages():
        content = message["content"] if len(message["content"]) <= 76 else message["content"][:74] + "…"
        print(f"      {message['role']:<9}: {content}")

    print("\n  · 접힌 기억도 쓰이는지 확인 — 요약 + 최근 3턴만 보내고 이어서 묻는다:")
    follow_up = "아까 말한 주문번호로 환불 진행해 주세요. 주문번호가 뭐였죠?"
    reply = call_llm(stm.to_messages() + [{"role": "user", "content": follow_up}],
                     temperature=0.2, max_tokens=200)
    print(f"      사용자: {follow_up}")
    print(f"      도우미: {reply.content.strip()}")

    with tempfile.TemporaryDirectory(prefix="ai_agent_ch07_") as tmp:
        tmp_dir = Path(tmp)
        ltm_path = tmp_dir / "long_term_memory.json"
        db_path = tmp_dir / "checkpoints.sqlite3"

        # ── B. 장기 메모리 ─────────────────────────────────────
        print()
        hr()
        print("[B] 장기 메모리 — 세션이 바뀌어도 남는 사실 저장 (JSON 파일)")
        session1_text = ("제 이름은 최성호이고, 저는 자바 개발자입니다. "
                         "제 노트북은 맥북 프로입니다. 주문번호는 ORD-1002입니다.")
        print(f"  세션 1 — 사용자: {session1_text}")
        ltm_session1 = LongTermMemory(ltm_path)
        for key, value in extract_facts(session1_text):
            ltm_session1.remember(key, value)
            print(f"    · 기억 저장: {key} = {value}")

        print("\n  세션 2 — 새 객체로 파일을 다시 읽는다(= 새 세션/재시작):")
        ltm_session2 = LongTermMemory(ltm_path)
        print(f"    불러온 사실: {json.dumps(ltm_session2.facts, ensure_ascii=False)}")
        for question in ("제 이름이 뭐였죠?", "제가 무슨 개발자라고 했나요?", "주문번호가 기억나나요?"):
            hits = ltm_session2.search(question)
            top = f"{hits[0][1]} ({hits[0][0]}, score={hits[0][2]})" if hits else "기억 없음"
            print(f"    Q: {question} → {top}")

        # ── C·D. 체크포인트 + HITL ──────────────────────────────
        print()
        hr()
        print("[C·D] 체크포인트 + 사람 확인(HITL) — 승인 전에는 절대 실행하지 않는다")
        cp = SqliteCheckpointer(db_path)
        wf = RefundWorkflow(cp, interrupt_before=("execute_refund",))

        print("\n  ① 스레드 T1 시작: start('T1', 'ORD-1002')")
        state, _ = wf.start("T1", "ORD-1002")
        print(f"     → status = {state['status']}  /  pending_node = {state['pending_node']}")
        print(f"     → 승인 요청: {state['approval_request']}")
        print(f"     → 아직 환불 실행 안 됨: refund_id={state['refund_id']!r}")
        print_history(cp, "T1")

        print("\n  ② (프로그램이 재시작됐다고 가정) 새 연결로 DB를 다시 연다")
        cp_after_restart = SqliteCheckpointer(db_path)
        wf2 = RefundWorkflow(cp_after_restart, interrupt_before=("execute_refund",))
        resumed, _ = wf2.resume("T1", approve=True)
        print(f"     → 사람이 '승인' → status = {resumed['status']}, refund_id = {resumed['refund_id']}")
        print(f"     → 최종 안내: {resumed['final_message']}")
        print("     → 실행 로그:")
        for line in resumed["log"]:
            print(f"         · {line}")
        print_history(cp_after_restart, "T1")

        # ── E. 거절 + Time travel ────────────────────────────────
        print()
        hr()
        print("[E] Time Travel — 거절한 스레드를 '승인 전 시점'으로 되감아 다르게 해 본다")
        st2, _ = wf2.start("T2", "ORD-1003")
        print(f"  ① T2 시작 → status={st2['status']} (pending={st2['pending_node']})")
        rej, _ = wf2.resume("T2", approve=False)
        print(f"  ② 승인 거절 → status={rej['status']}, refund_id={rej['refund_id']!r}")
        print(f"     → 최종 안내: {rej['final_message']}")
        print_history(cp_after_restart, "T2")

        interrupt_step = next(h["step"] for h in cp_after_restart.history("T2") if "interrupt" in h["node"])
        wf2.fork("T2", from_step=interrupt_step, new_thread_id="T2-fork")
        print(f"\n  ③ Time travel: T2 의 step {interrupt_step}(승인 대기 시점)을 T2-fork 로 되감기(fork)")
        ok, _ = wf2.resume("T2-fork", approve=True)
        print(f"     → 이번엔 승인 → status={ok['status']}, {ok['final_message']}")
        print_history(cp_after_restart, "T2-fork")

        print("\n  비교 — 같은 시점에서 갈라진 두 미래:")
        print(f"    · T2 (거절)      : {rej['final_message']}")
        print(f"    · T2-fork (승인) : {ok['final_message']}")

        cp.close()
        cp_after_restart.close()

    print()
    hr("═")
    print("  실제 LangGraph 와 비교")
    print("    · 단기 메모리 : checkpointer 가 메시지 State 를 저장 + trim/summarize 미들웨어")
    print("    · 장기 메모리 : InMemoryStore / LangGraph Store (또는 벡터 저장소)")
    print("    · 체크포인트  : from langgraph.checkpoint.memory import MemorySaver / SqliteSaver")
    print("                    app.invoke(input, config={'configurable': {'thread_id': 'T1'}})")
    print("    · HITL        : compile(interrupt_before=['execute_refund'])  또는 노드 안에서 interrupt()")
    print("                    승인 후 app.invoke(Command(resume=...), config) 로 재개")
    print("    · Time travel : app.get_state_history(config) → app.invoke(None, past_config)")
    hr("═")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
