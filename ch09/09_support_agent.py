"""9장 종합 실습 — 하나의 앱으로 합치기 (09_support_agent.py)

실행:
    python3 09_support_agent.py                              # 미리 적어 둔 7턴 시나리오 자동 실행
    python3 09_support_agent.py --interactive                # 직접 입력하며 대화
    python3 09_support_agent.py --memory-file ./my_memory.json   # 장기 메모리 파일 위치 지정

준비:
    루트의 llm_client.py 와 .env 를 둔다.

이 한 파일에 들어간 부품 (앞 장에서 하나씩 배운 것)
  · 가드레일  — 개인정보 가리기(마스킹), 빈 입력 차단, 토큰 예산 확인
  · 라우터    — LLM 이 문의 의도를 6가지로 분류
  · 도구 5종  — 주문 조회, 환불 가능 여부, 정책 검색, 환불 접수*, 상담원 티켓*  (* = 승인 필요)
  · RAG       — 정책 문서 8건을 TF-IDF 로 검색, 근거 인용, 근거 없으면 거절
  · 장기 메모리 — JSON 파일에 최근 주문번호·최근 환불 저장
  · 사람 확인 — 부수 효과가 있는 도구는 승인 뒤에만 실행
  · 통계      — 턴·도구 호출·RAG 적중·승인·토큰
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import call_llm, resolve_model, resolve_provider


def hr(char: str = "═", width: int = 74) -> None:
    print(char * width)


def estimate_tokens(text: str) -> int:
    return 0 if not text else max(1, (len(text) + 1) // 2)


# ══════════════════════════════════════════════════════════════════
# 1. 가드레일 — 개인정보 가리기(PII 마스킹) · 입력 검증
# ══════════════════════════════════════════════════════════════════
PHONE_RE = re.compile(r"(01[016789])[-.\s]?(\d{3,4})[-.\s]?(\d{4})")
EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")
RRN_RE = re.compile(r"(\d{6})[-]?(\d{7})")


def mask_pii(text: str) -> str:
    """전화번호·이메일·주민번호를 기록에도 남지 않게 가린다."""
    text = PHONE_RE.sub(lambda m: f"{m.group(1)}-****-{m.group(3)}", text)
    text = EMAIL_RE.sub(lambda m: f"{m.group(1)}***{m.group(2)}", text)
    text = RRN_RE.sub(lambda m: f"{m.group(1)}-*******", text)
    return text


# ══════════════════════════════════════════════════════════════════
# 2. RAG — 정책 문서 검색기 (TF-IDF + 코사인 유사도)
# ══════════════════════════════════════════════════════════════════
POLICY_DOCS: list[dict] = [
    {"id": "P-01", "title": "환불 및 반품 기간", "text":
        "제품을 받은 날로부터 14일 이내에 미개봉 상태라면 전액 환불이 가능합니다. "
        "개봉한 경우에는 7일 이내에 교환만 가능하며, 단순 변심에 의한 환불은 왕복 배송비를 고객이 부담합니다."},
    {"id": "P-02", "title": "환불 처리 기간", "text":
        "환불은 결제 수단으로 영업일 기준 3~5일 안에 처리됩니다. 카드 취소는 카드사 사정에 따라 최대 7일 걸릴 수 있습니다."},
    {"id": "P-03", "title": "환불 알림 문자 안내", "text":
        "환불 접수가 완료되면 등록된 휴대폰 번호로 처리 결과 문자를 보내드립니다. 회원 정보의 연락처가 최신인지 확인해 주세요."},
    {"id": "P-04", "title": "배송 기간", "text":
        "배송은 결제 후 2~3 영업일이 걸리며, 제주·도서산간은 1~2일 더 걸립니다. 주문 후 24시간 이내에는 주문 취소가 가능합니다."},
    {"id": "P-05", "title": "반품 배송비", "text":
        "단순 변심에 의한 반품은 왕복 배송비 5,000원을 고객이 부담합니다. 상품 불량이나 오배송은 판매자가 배송비를 부담합니다."},
    {"id": "P-06", "title": "교환 절차", "text":
        "교환은 수령 후 7일 이내에 신청할 수 있으며, 재고가 있을 때만 가능합니다. 교환 상품은 검수 후 2~3 영업일 안에 다시 발송됩니다."},
    {"id": "P-07", "title": "포인트 적립과 사용", "text":
        "포인트는 배송 완료 후 7일에 적립되며, 1,000포인트부터 현금처럼 사용할 수 있습니다. 포인트는 1년 뒤 자동 소멸됩니다."},
    {"id": "P-08", "title": "비밀번호 재설정", "text":
        "비밀번호 재설정은 로그인 화면의 '비밀번호 찾기'에서 가입 이메일로 인증코드를 받아 진행합니다. 인증코드는 10분간 유효합니다."},
]

WORD_RE = re.compile(r"[가-힣a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in WORD_RE.findall(text.lower()):
        tokens.append(word)
        if len(word) >= 2 and re.search(r"[가-힣]", word):
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
    return tokens


@dataclass
class PolicyHit:
    doc_id: str
    title: str
    text: str
    score: float


class PolicyRetriever:
    def __init__(self, docs: list[dict]) -> None:
        self.docs = docs
        tfs = [Counter(tokenize(doc["text"])) for doc in docs]
        n = len(docs)
        df: Counter = Counter()
        for tf in tfs:
            df.update(tf.keys())
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.default_idf = math.log(n + 1) + 1.0
        self.vectors = [self._normalize({t: (c / sum(tf.values())) * self.idf[t] for t, c in tf.items()})
                        for tf in tfs]

    @staticmethod
    def _normalize(vec: dict[str, float]) -> dict[str, float]:
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[PolicyHit]:
        tf = Counter(tokenize(query))
        total = sum(tf.values()) or 1
        qv = self._normalize({t: (c / total) * self.idf.get(t, self.default_idf) for t, c in tf.items()})
        scored = []
        for doc, vec in zip(self.docs, self.vectors):
            score = sum(w * vec.get(t, 0.0) for t, w in qv.items())
            scored.append(PolicyHit(doc["id"], doc["title"], doc["text"], round(score, 4)))
        scored.sort(key=lambda hit: -hit.score)
        return scored[:top_k]


def best_sentence(query: str, text: str) -> str:
    """검색된 정책 문서에서 질문과 가장 잘 맞는 문장 하나를 고른다 (근거 인용용)."""
    q = set(tokenize(query))
    best, best_score = text, -1.0
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        sentence = sentence.strip()
        if not sentence:
            continue
        st = tokenize(sentence)
        overlap = sum(1 for t in set(st) if t in q)
        score = overlap / math.sqrt(len(st) + 1)
        if score > best_score:
            best, best_score = sentence, score
    return best


# ══════════════════════════════════════════════════════════════════
# 3. 도구 상자 — ToolBox (도구 5종) + 업무 데이터
# ══════════════════════════════════════════════════════════════════
ORDERS: dict[str, dict] = {
    "ORD-1002": {"item": "노트북", "paid": 890_000, "days_since_delivery": 5, "status": "배송 완료"},
    "ORD-1003": {"item": "모니터", "paid": 320_000, "days_since_delivery": 25, "status": "배송 완료"},
    "ORD-1005": {"item": "키보드", "paid": 129_000, "days_since_delivery": 4, "status": "배송 완료"},
}
REFUND_WINDOW_DAYS = 14
RETRIEVAL_MIN_SCORE = 0.09        # 이 점수 미만이면 "문서에 근거 없음"으로 판단


@dataclass
class ToolSpec:
    name: str
    description: str
    func: Callable[..., dict]
    side_effect: bool = False     # True 면 사람의 승인(HITL) 후에만 실행
    calls: int = 0


class ToolBox:
    def __init__(self, retriever: PolicyRetriever) -> None:
        self.retriever = retriever
        self._tickets = 0
        self.tools: dict[str, ToolSpec] = {
            "lookup_order": ToolSpec(
                "lookup_order", "주문번호로 주문(상품, 결제금액, 수령 후 경과일)을 조회한다.", self._lookup_order),
            "check_refund_eligibility": ToolSpec(
                "check_refund_eligibility", "주문이 자동 환불 가능한지(수령 14일 이내) 확인한다.",
                self._check_refund_eligibility),
            "search_policy": ToolSpec(
                "search_policy", "사내 정책 문서에서 질문과 관련된 근거를 검색한다.", self._search_policy),
            "process_refund": ToolSpec(
                "process_refund", "환불을 실제로 접수한다. (돈이 나가는 부수 효과 → 승인 필요)",
                self._process_refund, side_effect=True),
            "create_ticket": ToolSpec(
                "create_ticket", "상담원에게 이관할 티켓을 생성한다. (부수 효과 → 승인 필요)",
                self._create_ticket, side_effect=True),
        }

    def specs(self) -> list[dict]:
        """LLM 에게 보낼 도구 목록 (OpenAI tools 형식)."""
        return [{"type": "function",
                 "function": {"name": t.name, "description": t.description, "parameters": {"type": "object"}}}
                for t in self.tools.values()]

    def call(self, name: str, **kwargs: Any) -> dict:
        """도구 실행. 예외를 밖으로 던지지 않고 {"ok": ...} dict 로 돌려준다."""
        tool = self.tools.get(name)
        if tool is None:
            return {"ok": False, "error": f"없는 도구: {name}"}
        tool.calls += 1
        try:
            result = tool.func(**kwargs)
            return {"ok": True, "result": result}
        except Exception as exc:                      # 오류를 밖으로 던지지 않고 결과로 돌려준다
            return {"ok": False, "error": str(exc)}

    # ── 도구 구현 ──────────────────────────────────────────────
    @staticmethod
    def _lookup_order(order_id: str) -> dict:
        order = ORDERS.get(order_id)
        if not order:
            raise ValueError(f"주문번호 {order_id}를 찾을 수 없습니다.")
        return {"order_id": order_id, **order}

    @staticmethod
    def _check_refund_eligibility(order_id: str) -> dict:
        order = ORDERS.get(order_id)
        if not order:
            raise ValueError(f"주문번호 {order_id}를 찾을 수 없습니다.")
        eligible = order["days_since_delivery"] <= REFUND_WINDOW_DAYS
        reason = (f"수령 {order['days_since_delivery']}일 차 — 환불 기간 {REFUND_WINDOW_DAYS}일 이내"
                  if eligible else
                  f"수령 {order['days_since_delivery']}일 차 — 환불 기간 {REFUND_WINDOW_DAYS}일 초과")
        return {"order_id": order_id, "eligible": eligible, "reason": reason}

    def _search_policy(self, query: str) -> dict:
        hits = self.retriever.search(query, top_k=3)
        good = [h for h in hits if h.score >= RETRIEVAL_MIN_SCORE]
        return {"hits": [{"doc_id": h.doc_id, "title": h.title, "text": h.text, "score": h.score,
                          "sentence": best_sentence(query, h.text)} for h in good],
                "best_score": hits[0].score if hits else 0.0}

    def _process_refund(self, order_id: str) -> dict:
        order = ORDERS.get(order_id)
        if not order:
            raise ValueError(f"주문번호 {order_id}를 찾을 수 없습니다.")
        return {"refund_id": "RF-" + order_id.split("-")[1], "order_id": order_id,
                "amount": order["paid"], "eta": "영업일 기준 3~5일"}

    def _create_ticket(self, reason: str) -> dict:
        self._tickets = getattr(self, "_tickets", 0) + 1
        return {"ticket_id": f"TKT-{2040 + self._tickets}", "reason": reason,
                "sla": "영업일 기준 1일 내 연락"}

    def total_calls(self) -> int:
        return sum(t.calls for t in self.tools.values())


# ══════════════════════════════════════════════════════════════════
# 4. 장기 메모리 — JSON 파일에 사실 저장
# ══════════════════════════════════════════════════════════════════
class LongTermMemory:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.facts: dict[str, str] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def remember(self, key: str, value: str) -> None:
        self.facts[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.facts, ensure_ascii=False, indent=2), encoding="utf-8")

    def recall(self, key: str) -> str | None:
        return self.facts.get(key)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, str, float]]:
        q = set(tokenize(query))
        scored = []
        for key, value in self.facts.items():
            fact_tokens = set(tokenize(key + " " + value))
            score = len(q & fact_tokens) / (len(fact_tokens) + 1)
            if score > 0:
                scored.append((key, value, round(score, 3)))
        scored.sort(key=lambda item: -item[2])
        return scored[:top_k]


# ══════════════════════════════════════════════════════════════════
# 5. 라우터 — LLM 이 문의 의도를 6가지로 분류
# ══════════════════════════════════════════════════════════════════
INTENTS = ("refund", "policy", "tech", "memory", "greeting", "unknown")

ROUTER_PROMPT = (
    "당신은 쇼핑몰 고객 지원 에이전트의 라우터입니다. 고객 문의를 다음 여섯 의도 중 하나로 분류하세요.\n"
    "- refund: 환불·반품·취소 요청\n"
    "- policy: 정책·규정·기간·배송·반품 배송비·문자 알림·포인트·비밀번호·교환 같은 안내 문의\n"
    "- tech: 오류·에러·앱 꺼짐·안 됨·로딩 같은 기술 문제\n"
    "- memory: 아까·기억·뭐였지 처럼 앞서 말한 내용을 되묻는 질문 (환불이라는 단어가 있어도 이쪽)\n"
    "- greeting: 인사만 하는 문의\n"
    "- unknown: 위 어디에도 맞지 않음\n"
    "반드시 의도 이름 한 단어만 답하세요."
)

KOREAN_HINTS = {
    "환불": "refund", "반품": "refund", "취소": "refund",
    "정책": "policy", "배송": "policy", "문자": "policy",
    "오류": "tech", "에러": "tech",
    "기억": "memory", "아까": "memory",
    "인사": "greeting", "안녕": "greeting",
}


def classify_intent(text: str) -> str:
    """LLM 이 문의의 의도를 한 단어로 분류한다. (LLM 호출 1번)"""
    resp = call_llm(
        [
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user", "content": text},
        ],
        temperature=0.0,
        max_tokens=10,
    )
    answer = resp.content.strip().lower()
    for intent in INTENTS:
        if intent in answer:
            return intent
    for word, intent in KOREAN_HINTS.items():
        if word in answer:
            return intent
    return "unknown"


# ══════════════════════════════════════════════════════════════════
# 6. SupportAgent — 라우팅 + 핸들러 + 사람 확인 + 통계
# ══════════════════════════════════════════════════════════════════
@dataclass
class TurnResult:
    user_input: str            # 마스킹된 입력 (기록용)
    intent: str
    reply: str
    trace: list[str] = field(default_factory=list)


class SupportAgent:
    def __init__(self, retriever: PolicyRetriever, toolbox: ToolBox, memory: LongTermMemory,
                 confirm_fn: Callable[[str], bool], token_budget: int = 4000) -> None:
        self.retriever = retriever
        self.toolbox = toolbox
        self.memory = memory
        self.confirm_fn = confirm_fn
        self.token_budget = token_budget
        self.history: list[dict] = []          # 단기 메모리(이 세션의 대화 메시지)
        self.stats = {"turns": 0, "tool_calls": 0, "rag_searches": 0, "rag_hits": 0,
                      "pii_masked": 0, "confirmations": 0, "confirm_approved": 0,
                      "blocked": 0, "prompt_tokens": 0, "completion_tokens": 0}

    # ── 작은 도우미들 ──────────────────────────────────────────
    def _rag(self, query: str, trace: list[str]) -> list[PolicyHit]:
        """search_policy 도구를 호출해 정책 문서를 검색한다 (점수가 기준 미만인 문서는 버린다)."""
        self.stats["rag_searches"] += 1
        res = self._tool("search_policy", trace, query=query)
        if not res["ok"]:
            return []
        hits = [PolicyHit(h["doc_id"], h["title"], h["text"], h["score"]) for h in res["result"]["hits"]]
        self.stats["rag_hits"] += len(hits)
        if hits:
            trace.append("RAG → " + ", ".join(f"{h.doc_id}({h.score})" for h in hits))
        else:
            trace.append(f"RAG → 근거 없음 (best_score {res['result']['best_score']} < {RETRIEVAL_MIN_SCORE})")
        return hits

    def _tool(self, name: str, trace: list[str], **kwargs: Any) -> dict:
        self.stats["tool_calls"] += 1
        res = self.toolbox.call(name, **kwargs)
        args_text = json.dumps(kwargs, ensure_ascii=False)
        if res["ok"]:
            preview = json.dumps(res["result"], ensure_ascii=False)
            trace.append(f"tool {name}({args_text}) → {preview[:88]}{'…' if len(preview) > 88 else ''}")
        else:
            trace.append(f"tool {name}({args_text}) → ERROR: {res['error']}")
        return res

    def _hitl(self, question: str, trace: list[str]) -> bool:
        """부수 효과가 있는 도구 앞에서 사람의 승인을 받는다."""
        self.stats["confirmations"] += 1
        approved = bool(self.confirm_fn(question))
        if approved:
            self.stats["confirm_approved"] += 1
        trace.append(f"HITL 승인 요청: {question} → 사용자: {'승인(네)' if approved else '거절(아니요)'}")
        return approved

    def _policy_line(self, query: str, hits: list[PolicyHit]) -> str:
        if not hits:
            return ""
        top = hits[0]
        sentence = best_sentence(query, top.text)
        return f"{sentence} [{top.doc_id} {top.title}]"

    def _compose(self, instruction: str, facts: str, trace: list[str]) -> str:
        """[안내 지침]과 [사실]만 근거로 고객 답변을 만든다. (LLM 호출 1번)"""
        resp = call_llm(
            [
                {"role": "system", "content": (
                    "당신은 쇼핑몰 고객 지원 상담원입니다. 아래 [안내 지침]과 [사실]에 있는 내용만으로 "
                    "고객에게 한국어 두세 문장으로 친절하게 답하세요. 사실에 없는 내용은 지어내지 말고, "
                    "금액·번호·기간은 그대로 적으세요. 근거 문서가 있으면 문장 끝에 [문서ID 제목]을 붙이세요."
                )},
                {"role": "user", "content": f"[안내 지침]\n{instruction}\n\n[사실]\n{facts}"},
            ],
            temperature=0.2,
            max_tokens=350,
        )
        trace.append(f"compose: LLM 답변 생성 ({len(resp.content.strip())}자)")
        return resp.content.strip()

    # ── 메인 진입점: 한 턴 처리 ─────────────────────────────────
    def handle(self, user_input: str) -> TurnResult:
        trace: list[str] = []

        # ① 가드레일: 입력 검증 · 개인정보 가리기 · 토큰 예산
        raw = (user_input or "").strip()
        masked = mask_pii(raw)
        if masked != raw:
            self.stats["pii_masked"] += 1
            trace.append("guard: 개인정보 마스킹 적용 (전화번호·이메일·주민번호 → ****)")
        if not masked:
            self.stats["blocked"] += 1
            return TurnResult("", "blocked", "질문이 비어 있습니다. 무엇을 도와드릴까요?",
                              trace + ["guard: 빈 입력 차단"])
        used = self.stats["prompt_tokens"] + self.stats["completion_tokens"]
        if used >= self.token_budget:
            self.stats["blocked"] += 1
            return TurnResult(masked, "blocked", "세션 토큰 예산을 모두 사용했습니다. 새 세션에서 이어가 주세요.",
                              trace + [f"guard: 토큰 예산 초과 차단 ({used}/{self.token_budget})"])

        # ② 라우터 (LLM)
        intent = classify_intent(masked)
        trace.append(f"router: intent={intent}")

        # ③ 핸들러 (의도별 갈래)
        handler = {
            "greeting": self._h_greeting,
            "memory": self._h_memory,
            "refund": self._h_refund,
            "tech": self._h_tech,
            "policy": self._h_policy,
            "unknown": self._h_unknown,
            "blocked": self._h_unknown,
        }[intent]
        reply = handler(masked, trace)

        # ④ 응답·통계·단기 메모리 기록
        self.history.append({"role": "user", "content": masked})
        self.history.append({"role": "assistant", "content": reply})
        self.stats["turns"] += 1
        self.stats["prompt_tokens"] += estimate_tokens(masked) + 8
        self.stats["completion_tokens"] += estimate_tokens(reply)
        return TurnResult(masked, intent, reply, trace)

    # ── 의도별 핸들러 ──────────────────────────────────────────
    def _h_greeting(self, text: str, trace: list[str]) -> str:
        return "안녕하세요! 주문·환불·배송·정책 문의를 도와드리는 지원 에이전트입니다. 무엇을 도와드릴까요?"

    def _h_memory(self, text: str, trace: list[str]) -> str:
        hits = self.memory.search(text)
        trace.append("memory.search → " + (", ".join(f"{k}({s})" for k, _, s in hits) if hits else "결과 없음"))
        if not hits:
            return "아직 기억하고 있는 정보가 없습니다. 주문번호나 환불 신청 내역을 먼저 말씀해 주세요."
        parts = [f"{k}={v}" for k, v, _ in hits]
        return "제가 기억하고 있는 내용은 " + ", ".join(parts) + " 입니다."

    def _h_refund(self, text: str, trace: list[str]) -> str:
        # 1) 주문번호 찾기: 입력에 있으면 쓰고, 없으면 장기 메모리(최근 주문번호)에서 꺼낸다
        match = re.search(r"ORD-\d+", text)
        order_id = match.group(0) if match else self.memory.recall("최근 주문번호")
        if not order_id:
            return "주문번호(예: ORD-1002)를 알려주시면 환불 가능 여부를 확인해 드릴게요."
        if match is None:
            trace.append(f"memory.recall → 최근 주문번호={order_id}")

        # 2) 주문 조회 (도구)
        lookup = self._tool("lookup_order", trace, order_id=order_id)
        if not lookup["ok"]:
            return f"{order_id} 주문을 찾을 수 없습니다. 주문번호를 다시 확인해 주세요."
        order = lookup["result"]
        self.memory.remember("최근 주문번호", order_id)

        # 3) 환불 가능 여부 (도구) + 정책 근거 (RAG)
        elig = self._tool("check_refund_eligibility", trace, order_id=order_id)["result"]
        query_text = "환불 기간 14일 미개봉"
        hits = self._rag(query_text, trace)
        policy_text = self._policy_line(query_text, hits)

        if not elig["eligible"]:
            # 자동 처리 불가 → 설명 + 상담원 티켓(사람 확인)
            question = f"상담원 이관 티켓을 생성할까요? (사유: {elig['reason']})"
            if self._hitl(question, trace):
                ticket = self._tool("create_ticket", trace,
                                    reason=f"{order_id} 환불 예외: {elig['reason']}")["result"]
                return self._compose(
                    "자동 환불이 어렵다는 점을 설명하고, 상담원 이관 티켓을 만들었다는 점과 접수 번호·연락 일정을 안내하세요.",
                    f"주문 {order_id}({order['item']}) / 판정: {elig['reason']} / 티켓 번호: {ticket['ticket_id']} / "
                    f"연락: {ticket['sla']} / 근거: {policy_text}",
                    trace,
                )
            return self._compose(
                "자동 환불이 어렵다는 점을 설명하고, 고객이 원하지 않아 티켓은 만들지 않았다고 안내하세요.",
                f"주문 {order_id}({order['item']}) / 판정: {elig['reason']} / 근거: {policy_text}",
                trace,
            )

        # 4) 자동 환불 가능 → 돈이 나가는 도구 앞에서 사람 확인(HITL)
        question = f"주문 {order_id}({order['item']}, {order['paid']:,}원)을 환불 접수할까요?"
        if not self._hitl(question, trace):
            return f"환불 접수를 취소했습니다. 주문 {order_id} 건은 그대로 유지됩니다."

        refund = self._tool("process_refund", trace, order_id=order_id)["result"]
        self.memory.remember("최근 환불", f"{order_id} / 환불번호 {refund['refund_id']} / {refund['amount']:,}원")
        return self._compose(
            "환불 접수가 완료되었음을 안내하고 환불번호·금액·처리 기간을 알려 주세요.",
            f"주문 {order_id}({order['item']}) / 환불 금액 {refund['amount']:,}원 / "
            f"환불번호 {refund['refund_id']} / 처리 기간: {refund['eta']} / 근거: {policy_text}",
            trace,
        )

    def _h_tech(self, text: str, trace: list[str]) -> str:
        hits = self._rag(text, trace)
        if hits:
            top = hits[0]
            sentence = best_sentence(text, top.text)
            return self._compose(
                "정책 문서에서 찾은 해결 방법을 안내하고, 문장 끝에 출처를 붙이세요.",
                f"질문: {text} / 근거 문장: {sentence} / 문서: [{top.doc_id} {top.title}] (유사도 {top.score})",
                trace,
            )
        # 문서에 없음 → 지어내지 않고 상담원 티켓을 제안(사람 확인)
        question = "관련 문서를 찾지 못했습니다. 상담원 티켓을 생성할까요?"
        if self._hitl(question, trace):
            ticket = self._tool("create_ticket", trace, reason=f"문서 없음: {text[:36]}")["result"]
            return self._compose(
                "제공된 문서에서 해결 방법을 찾지 못했음을 안내하고, 상담원 티켓 접수 번호와 연락 일정을 알려 주세요.",
                f"질문: {text} / 검색 결과: 근거 없음 / 티켓 번호: {ticket['ticket_id']} / 연락: {ticket['sla']}",
                trace,
            )
        return "제공된 문서에서 해결 방법을 찾지 못했습니다. 티켓은 만들지 않았습니다. 증상을 조금 더 알려주시겠어요?"

    def _h_policy(self, text: str, trace: list[str]) -> str:
        hits = self._rag(text, trace)
        if not hits:
            return "관련 정책 문서를 찾지 못했어요. 다른 표현으로 질문해 주시거나 상담원 연결을 말씀해 주세요."
        top = hits[0]
        sentence = best_sentence(text, top.text)
        return self._compose(
            "검색된 정책 문서의 문장만 근거로 답하고, 문장 끝에 [문서ID 제목]을 붙이세요.",
            f"질문: {text} / 근거 문장: {sentence} / 문서: [{top.doc_id} {top.title}] (유사도 {top.score})",
            trace,
        )

    def _h_unknown(self, text: str, trace: list[str]) -> str:
        return ("죄송합니다, 잘 이해하지 못했어요. 주문·환불·배송·정책 문의 중 무엇을 도와드릴까요? "
                "(예: '주문번호 ORD-1002 환불하고 싶어요')")


# ══════════════════════════════════════════════════════════════════
# 7. 대화 실행 (자동 시나리오 / 직접 입력)
# ══════════════════════════════════════════════════════════════════
def print_turn(no: int, res: TurnResult) -> None:
    hr("─")
    print(f"  턴 {no} · 사용자: {res.user_input}")
    print("  [에이전트 흐름]")
    for i, line in enumerate(res.trace, 1):
        print(f"    {i}. {line}")
    print(f"  [응답] {res.reply}")


def print_stats(agent: SupportAgent, toolbox: ToolBox) -> None:
    s = agent.stats
    print(f"  · 대화 턴 수        : {s['turns']}")
    print(f"  · 도구 호출         : {s['tool_calls']}회  (도구별: " +
          ", ".join(f"{k}={t.calls}" for k, t in toolbox.tools.items()) + ")")
    print(f"  · RAG 검색/적중     : {s['rag_searches']}회 / {s['rag_hits']}건")
    print(f"  · 개인정보 가리기   : {s['pii_masked']}건")
    print(f"  · HITL 승인 요청    : {s['confirmations']}회 (승인 {s['confirm_approved']}회)")
    print(f"  · 차단              : {s['blocked']}회")
    print(f"  · 토큰(근사)        : prompt {s['prompt_tokens']} + completion {s['completion_tokens']} "
          f"= {s['prompt_tokens'] + s['completion_tokens']} / 예산 {agent.token_budget}")
    print(f"  · 장기 메모리(fact) : {json.dumps(agent.memory.facts, ensure_ascii=False)}")


def run_scripted(agent: SupportAgent) -> None:
    script = [
        ("안녕하세요, 주문번호 ORD-1002 노트북을 환불하고 싶어요.", "네"),
        ("제 번호는 010-1234-5678이고 이메일은 hong@example.com 인데, 처리 결과를 문자로 받을 수 있나요?", None),
        ("아까 내가 환불 신청한 주문번호가 뭐였지?", None),
        ("앱이 자꾸 꺼져요.", "네"),
        ("주문번호 ORD-1003 모니터도 환불하고 싶어요.", "네"),
        ("배송은 며칠 걸리나요?", None),
        ("주문번호 ORD-1005 키보드도 반품할게요.", "아니요"),
    ]
    print("\n[시나리오 자동 실행]  승인 질문에 사람이 '네' 또는 '아니요'로 답한 것으로 미리 적어 두었습니다.")
    for i, (text, confirm_answer) in enumerate(script, 1):
        if confirm_answer is None:
            res = agent.handle(text)
        else:
            # 이번 턴에서 승인 질문이 나왔을 때만 미리 적어 둔 대답을 돌려주는 1회용 확인 함수
            queue = [confirm_answer]

            def one_shot(question: str, q: list[str] = queue) -> bool:
                answer = q.pop(0) if q else "아니요"
                return answer.strip() in ("네", "예", "승인", "y", "Y", "yes")

            agent.confirm_fn = one_shot
            res = agent.handle(text)
        print_turn(i, res)


def run_interactive(agent: SupportAgent) -> None:
    print("\n[직접 입력 모드] 질문을 입력하세요. 종료: exit / quit")
    print("  승인 질문이 나오면 y(승인) 또는 n(거절)을 입력합니다.")
    while True:
        try:
            text = input("\n  사용자> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  종료합니다.")
            break
        if text.lower() in ("exit", "quit", "q", ""):
            print("  종료합니다.")
            break

        def ask(question: str) -> bool:
            print(f"    [HITL 확인] {question}")
            try:
                answer = input("    승인할까요? (y/n)> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return False
            return answer in ("y", "yes", "네", "예")

        agent.confirm_fn = ask
        res = agent.handle(text)
        print_turn(agent.stats["turns"], res)


def main() -> int:
    parser = argparse.ArgumentParser(description="고객 지원 에이전트 종합 실습 (9장)")
    parser.add_argument("--interactive", action="store_true", help="직접 입력하며 대화")
    parser.add_argument("--memory-file", default="", help="장기 메모리 JSON 파일 경로 (기본: 임시 폴더)")
    args = parser.parse_args()

    provider = resolve_provider()
    print()
    hr()
    print("  9장 종합 실습 · 고객 지원 에이전트 (09_support_agent.py)")
    print("  (가드레일 + 라우터 + 도구 5종 + RAG + 장기 메모리 + 사람 확인)")
    print(f"  사용할 제공자: {provider} (model: {resolve_model(provider)})")
    hr()
    print("\n[구성]")
    print("  · 라우터      : greeting / memory / refund / tech / policy / unknown  (LLM 분류)")
    print("  · 도구 5종    : lookup_order, check_refund_eligibility, search_policy, process_refund*, create_ticket*")
    print("                  (* = 부수 효과 있음 → 사람 확인(HITL) 승인 후에만 실행)")
    print("  · RAG 정책문서: " + ", ".join(f"{d['id']}={d['title']}" for d in POLICY_DOCS))
    print(f"  · RAG 최소점수: {RETRIEVAL_MIN_SCORE} 미만이면 '근거 없음'으로 거절 (지어내지 않음)")
    print("  · 장기 메모리 : JSON 파일 — 최근 주문번호 / 최근 환불")

    tmp_ctx = None
    if args.memory_file:
        memory_path = Path(args.memory_file)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ai_agent_ch09_")
        memory_path = Path(tmp_ctx.name) / "support_memory.json"

    retriever = PolicyRetriever(POLICY_DOCS)
    toolbox = ToolBox(retriever)
    memory = LongTermMemory(memory_path)
    agent = SupportAgent(retriever, toolbox, memory, confirm_fn=lambda q: False, token_budget=4000)

    if args.interactive:
        run_interactive(agent)
    else:
        run_scripted(agent)
        print()
        hr()
        print("[세션 통계 — 지켜보기(관측)이자 비용·안전 점검표]")
        print_stats(agent, toolbox)

        print("\n[다음 장에서 이 부품을 실제 프레임워크로 옮기면]")
        print("  · 라우터(classify_intent) → model.with_structured_output(IntentResult) + 조건부 엣지  (10장 02)")
        print("  · 도구 5종(ToolBox)       → @tool + create_agent(model, tools=[...])                  (10장 01·04)")
        print("  · 정책 검색(RAG)          → InMemoryVectorStore + 검색 @tool + '근거 없으면 모른다'     (10장 04)")
        print("  · 장기 메모리·승인        → checkpointer + interrupt() + Command(resume=...)            (10장 03)")
        print("  · 역할 나누기(라우터+핸들러) → Subgraph · Supervisor · Hand-off                          (10장 05)")
        print("  · 기록(trace)·통계        → LangSmith 트레이싱 (LANGSMITH_TRACING)                      (10장 10.11)")

    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    print()
    hr()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
