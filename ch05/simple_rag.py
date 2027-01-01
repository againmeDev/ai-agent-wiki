#!/usr/bin/env python3
"""5장 실습 — 내 문서 찾아 답하기 (simple_rag.py)

실행:
    python3 simple_rag.py

배우는 것
  RAG = Retriever(검색) + Generator(생성). LLM의 기억에 기대지 않고, "우리 문서"에서 찾은 근거로 답한다.

    ① 문서 → 청크(조각)로 나누기 (chunking, 겹침 overlap)
    ② 청크 → 벡터(TF-IDF, 표준 라이브러리로 직접)로 색인
    ③ 질문 → 같은 방식으로 벡터화 → 코사인 유사도 top-k 검색
    ④ 검색된 근거가 있을 때만, 그 근거를 LLM에게 붙여 주고 "근거만으로 답하라"고 시킨다.
       근거가 약하면 LLM을 부르기 전에 멈추고 "문서에서 찾을 수 없습니다"라고 말한다(grounded refusal).
    ⑤ 답변에는 출처(청크 id, 제목, 유사도)를 붙인다.

준비: 루트의 llm_client.py 와 .env 가 있어야 합니다.
  LLM_PROVIDER=copilot 로 설정하면 GitHub Copilot CLI(copilot -p)를 사용합니다.
  키가 없고 copilot.exe가 PATH에 있으면 자동으로 Copilot CLI를 선택합니다.
  (문서 8건은 학습용 예시 데이터이고, 검색기 부분은 API 키 없이도 동작합니다)
"""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import call_llm, resolve_model, resolve_provider


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def hr(char: str = "-", width: int = 72) -> None:
    print(char * width)


# ══════════════════════════════════════════════════════════════════
# 1. 원본 문서 (학습용 예시 데이터 — 사내 안내서)
# ══════════════════════════════════════════════════════════════════
DOCUMENTS: list[dict] = [
    {"id": "doc-01", "title": "노트북 및 IT 장비 지급·분실 규정", "text":
        "신규 입사자에게는 입사 첫 주에 노트북 1대와 모니터가 지급됩니다. 노트북은 3년마다 교체 신청을 할 수 있으며, "
        "부서장 승인 후 IT팀이 처리합니다. 노트북을 분실하거나 도난당한 경우에는 즉시 IT팀과 보안팀에 신고하고 분실 신고서를 제출해야 합니다. "
        "고의나 중과실이 확인되면 수리비의 일부를 본인이 부담할 수 있습니다."},
    {"id": "doc-02", "title": "재택근무 및 VPN 사용 안내", "text":
        "재택근무는 주 2회까지 신청할 수 있으며, 팀장 승인을 받아야 합니다. 사내 시스템에 접속할 때는 반드시 회사 VPN을 사용해야 하며, "
        "공용 와이파이에서 VPN 없이 접속하는 것은 금지됩니다. VPN 연결 오류가 계속되면 IT 헬프데스크(내선 1234)에 문의합니다."},
    {"id": "doc-03", "title": "경비 정산 및 법인카드 사용 규정", "text":
        "법인카드는 업무 경비 목적으로만 사용할 수 있으며, 개인 물품 구매는 금지됩니다. 사용 후 7일 이내에 영수증을 첨부해 경비 정산 시스템에 등록해야 합니다. "
        "30만 원 이상의 지출은 사전 승인이 필요합니다. 정산이 늦어지면 다음 달 카드 한도가 제한될 수 있습니다."},
    {"id": "doc-04", "title": "연차·휴가 신청 절차", "text":
        "연차는 사용 3일 전까지 그룹웨어에서 신청하는 것을 원칙으로 합니다. 급한 사정이 있으면 당일에도 팀장에게 구두로 알리고 사후 승인을 받을 수 있습니다. "
        "반차는 오전·오후로 나누어 쓸 수 있으며, 연차는 다음 해 3월 31일까지 이월됩니다."},
    {"id": "doc-05", "title": "정보보안 — 비밀번호와 2단계 인증", "text":
        "사내 계정 비밀번호는 90일마다 변경해야 하며, 12자 이상의 영문·숫자·특수문자 조합을 사용합니다. 모든 업무 시스템은 2단계 인증(OTP)을 켜야 합니다. "
        "비밀번호를 잃어버렸을 때는 로그인 화면의 '비밀번호 찾기'에서 가입 이메일로 인증코드를 받아 재설정합니다. 동료의 계정을 대신 사용하는 것은 금지됩니다."},
    {"id": "doc-06", "title": "신규 입사자 온보딩 일정", "text":
        "신규 입사자 온보딩은 매주 월요일 오전 10시에 본사 3층 교육장에서 진행됩니다. 첫날에는 사원증 발급, 보안 서약서 작성, 장비 수령이 포함됩니다. "
        "온보딩 일정은 인사팀이 입사 전주 금요일에 이메일로 안내합니다."},
    {"id": "doc-07", "title": "장애 대응 및 에스컬레이션 절차", "text":
        "서비스 장애가 발생하면 담당자는 10분 이내에 장애 공지 채널에 알리고, 30분 안에 1차 원인을 공유합니다. "
        "고객 영향이 1시간을 넘기면 팀장과 CTO에게 에스컬레이션합니다. 장애 종료 후 3일 이내에 사후 보고서(포스트모템)를 작성합니다."},
    {"id": "doc-08", "title": "환불 및 반품 정책", "text":
        "제품을 받은 날로부터 14일 이내에 미개봉 상태라면 전액 환불이 가능합니다. 개봉한 경우에는 7일 이내에 교환만 가능하며, "
        "단순 변심에 의한 환불은 왕복 배송비를 고객이 부담합니다. 환불은 결제 수단으로 영업일 기준 3~5일 안에 처리됩니다."},
]


# ══════════════════════════════════════════════════════════════════
# 2. 청킹 — 문서를 검색하기 좋은 크기로 자른다 (문장 경계 + 겹침)
# ══════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Chunk:
    chunk_id: str    # 예: doc-01#0
    doc_id: str
    title: str
    text: str


SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_BOUNDARY.split(text) if s and s.strip()]


def chunk_text(text: str, chunk_size: int = 140, overlap: int = 40) -> list[str]:
    """문장 단위로 모으다가 chunk_size(글자)를 넘으면 새 청크를 시작한다.
    새 청크에는 직전 청크의 뒤쪽 문장을 overlap 글자까지 겹쳐 넣어 문맥이 끊기지 않게 한다."""
    chunks: list[str] = []
    current: list[str] = []
    for sent in split_sentences(text):
        if current and len(" ".join(current + [sent])) > chunk_size:
            chunks.append(" ".join(current))
            # 겹침(overlap): 뒤쪽 문장부터 overlap 글자 이내로 유지
            tail: list[str] = []
            for prev in reversed(current):
                if len(" ".join([prev] + tail)) <= overlap:
                    tail.insert(0, prev)
                else:
                    break
            current = tail
        current.append(sent)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(documents: list[dict], chunk_size: int = 140, overlap: int = 40) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in documents:
        for i, piece in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            out.append(Chunk(chunk_id=f"{doc['id']}#{i}", doc_id=doc["id"], title=doc["title"], text=piece))
    return out


# ══════════════════════════════════════════════════════════════════
# 3. 토큰화 — 한국어 형태소 분석기 없이 '단어 + 한글 음절 2-gram'
#    ('노트북을'과 '노트북은'이 '노트', '트북' 음절 2-gram 을 공유 → 조사 변화에 강해진다)
# ══════════════════════════════════════════════════════════════════
WORD_RE = re.compile(r"[가-힣a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in WORD_RE.findall(text.lower()):
        tokens.append(word)
        if len(word) >= 2 and re.search(r"[가-힣]", word):
            for i in range(len(word) - 1):
                tokens.append(word[i:i + 2])
    return tokens


# ══════════════════════════════════════════════════════════════════
# 4. TF-IDF 검색기 (표준 라이브러리로 직접 구현)
# ══════════════════════════════════════════════════════════════════
@dataclass
class SearchHit:
    chunk: Chunk
    score: float


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.n_docs = len(chunks)
        tfs = [Counter(tokenize(c.text)) for c in chunks]
        df: Counter = Counter()
        for tf in tfs:
            df.update(tf.keys())
        # smoothed IDF: log((N+1)/(df+1)) + 1  — 모든 청크에 나오는 흔한 단어는 낮은 가중치
        self.idf = {t: math.log((self.n_docs + 1) / (cnt + 1)) + 1.0 for t, cnt in df.items()}
        self._default_idf = math.log(self.n_docs + 1) + 1.0
        self.vectors = [self._to_vector(tf) for tf in tfs]
        self.vocab_size = len(self.idf)

    def _to_vector(self, tf: Counter) -> dict[str, float]:
        total = sum(tf.values()) or 1
        vec = {t: (cnt / total) * self.idf[t] for t, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def query_vector(self, query: str) -> dict[str, float]:
        tf = Counter(tokenize(query))
        total = sum(tf.values()) or 1
        vec = {t: (cnt / total) * self.idf.get(t, self._default_idf) for t, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        qv = self.query_vector(query)
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            # 둘 다 단위 벡터로 정규화했으므로 내적 = 코사인 유사도
            score = sum(w * vec.get(t, 0.0) for t, w in qv.items())
            scored.append(SearchHit(chunk=chunk, score=round(score, 4)))
        scored.sort(key=lambda h: -h.score)
        return scored[:top_k]


# ══════════════════════════════════════════════════════════════════
# 5. 근거 기반 답변기 — 검색 결과가 약하면 LLM을 부르지 않고 거절한다
# ══════════════════════════════════════════════════════════════════
REFUSAL_TEXT = "제공된 사내 문서에서 관련 근거를 찾을 수 없습니다. 인사팀 또는 IT 헬프데스크에 문의해 주세요."

SYSTEM_PROMPT = (
    "당신은 사내 안내 문서를 찾아 답해 주는 도우미입니다.\n"
    "아래 <context> 안에 있는 내용만 근거로 한국어로 답하세요.\n"
    "근거로 쓴 문장 끝에는 [1], [2] 처럼 context 의 번호를 붙이세요.\n"
    "<context> 에 없는 내용은 아는 척하지 말고 '제공된 문서에서 찾을 수 없습니다'라고 답하세요."
)


class GroundedAnswerer:
    """검색(Retriever) + 생성(Generator=LLM). 근거가 약하면 생성 단계로 가지 않는다."""

    def __init__(self, retriever: TfidfRetriever, min_score: float = 0.10,
                 top_k: int = 3, max_citations: int = 2) -> None:
        self.retriever = retriever
        self.min_score = min_score
        self.top_k = top_k
        self.max_citations = max_citations

    def answer(self, question: str) -> dict:
        hits = self.retriever.search(question, top_k=self.top_k)
        good = [h for h in hits if h.score >= self.min_score]

        # 근거가 약하면 LLM에게 묻지 않고 거절한다 — 지어내기(할루시네이션)를 막는 첫 번째 안전장치
        if not good:
            return {"grounded": False, "answer": REFUSAL_TEXT, "citations": [], "hits": hits, "tokens": 0}

        selected = good[:self.max_citations]
        context = "\n\n".join(
            f"[{rank}] ({hit.chunk.chunk_id} / {hit.chunk.title})\n{hit.chunk.text}"
            for rank, hit in enumerate(selected, 1)
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"질문: {question}\n\n<context>\n{context}\n</context>"},
        ]
        resp = call_llm(messages, temperature=0.0, max_tokens=500)

        citations = [
            {
                "ref": rank,
                "chunk_id": hit.chunk.chunk_id,
                "doc_id": hit.chunk.doc_id,
                "title": hit.chunk.title,
                "score": hit.score,
            }
            for rank, hit in enumerate(selected, 1)
        ]
        return {"grounded": True, "answer": resp.content, "citations": citations,
                "hits": hits, "tokens": resp.total_tokens}


# ══════════════════════════════════════════════════════════════════
# 6. 데모 실행
# ══════════════════════════════════════════════════════════════════
QUESTIONS: list[str] = [
    "노트북을 분실하면 어떻게 해야 하나요?",
    "연차는 며칠 전에 신청해야 하나요?",
    "법인카드로 개인 물품을 살 수 있나요?",
    "환불은 보통 얼마나 걸리나요?",
    "해외여행 항공권 환급 규정이 궁금합니다",   # 문서에 없는 내용 → 거절해야 함
]


def main() -> None:
    print()
    hr("=")
    print("  5장 · RAG 기초 — 청킹 → TF-IDF 검색 → 근거를 붙여 LLM에게 묻고, 근거 없으면 거절")
    hr("=")
    provider = resolve_provider()
    print(f"사용할 제공자: {provider} (model: {resolve_model(provider)})")

    # ── [1] 청킹 ──────────────────────────────────────────────
    chunks = build_chunks(DOCUMENTS, chunk_size=140, overlap=40)
    print(f"\n[1] 문서 {len(DOCUMENTS)}건 → 청크 {len(chunks)}개 (chunk_size=140자, overlap=40자)")
    print("  예) doc-01 의 청크:")
    for c in chunks:
        if c.doc_id == "doc-01":
            print(f"    · {c.chunk_id}: {c.text}")

    retriever = TfidfRetriever(chunks)
    print(f"  · 어휘(토큰) 수: {retriever.vocab_size}개 (단어 + 한글 음절 2-gram)")
    demo_text = "노트북을 분실하면"
    print(f"  · 토큰화 예시 '{demo_text}' → {tokenize(demo_text)}")

    answerer = GroundedAnswerer(retriever, min_score=0.10, top_k=3)

    # ── [2] 질문별 검색 + 답변 ──────────────────────────────────
    for i, question in enumerate(QUESTIONS, 1):
        print()
        hr()
        print(f"  질문 {i}: {question}")
        res = answerer.answer(question)
        print("  검색 결과 top-3:")
        for rank, h in enumerate(res["hits"], 1):
            text = h.chunk.text if len(h.chunk.text) <= 52 else h.chunk.text[:50] + "…"
            mark = "✓" if h.score >= answerer.min_score else " "
            print(f"    {rank}. [{h.score:.4f}] {mark} {h.chunk.chunk_id} ({h.chunk.title}) — {text}")
        print(f"  답변 (grounded={res['grounded']}):")
        for line in res["answer"].splitlines():
            print(f"    {line}")
        for c in res["citations"]:
            print(f"    출처 [{c['ref']}] {c['chunk_id']} · {c['title']} · 유사도 {c['score']}")
        if res["grounded"]:
            print(f"    (이 답에 쓴 토큰 {res['tokens']})")

    # ── [3] 마무리 ────────────────────────────────────────────
    print()
    hr()
    print("  핵심 정리")
    print("    ① 청킹: 너무 크면 검색이 뭉개지고, 너무 작으면 문맥이 끊긴다 → 겹침(overlap)으로 보완")
    print("    ② 검색 점수가 min_score 미만이면 LLM에게 묻기 전에 멈춘다 → 지어내기(할루시네이션) 예방")
    print("    ③ 답변에는 항상 출처(문서 id, 청크 id)를 붙인다 → 사용자가 검증할 수 있다")
    print()
    print("  한계와 다음 단계 — 키워드(TF-IDF) 검색의 약점")
    print("    · '잃어버리면'과 '분실'처럼 다른 단어지만 뜻이 같은 말(동의어)은 잘 못 찾는다.")
    print("    · 실제 서비스에서는 임베딩 모델 + 벡터DB(FAISS, Chroma, pgvector)")
    print("      + BM25(키워드) 결합(하이브리드) + 리랭커(cross-encoder)로 바꿔 끼우면 검색 품질이 크게 올라간다.")
    hr("═")


if __name__ == "__main__":
    main()
