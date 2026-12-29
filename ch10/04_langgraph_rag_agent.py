"""10장 실습 04 — LangGraph RAG 에이전트 (04_langgraph_rag_agent.py)

실행: python3 04_langgraph_rag_agent.py   (준비: 같은 폴더에 lc_common.py 와 .env, numpy)
배우는 것: 해싱 임베딩 + InMemoryVectorStore · 검색 @tool · ToolNode 와 tools_condition 순환 ·
          검색 점수가 낮으면 근거 없음으로 거절
"""
import argparse
import hashlib
import math
import re

from lc_common import prepare_model, print_message_trace

# 검색 점수(코사인 유사도) 하한선. 이보다 낮으면 "근거 없음"으로 거절한다.
MIN_SCORE = 0.13

DOCUMENTS = [
    ("P-01", "환불 및 반품 기간",
     "제품을 받은 날로부터 14일 이내에 미개봉 상태라면 전액 환불이 가능합니다. 개봉한 경우에는 7일 이내 교환만 가능합니다."),
    ("P-02", "환불 처리 기간",
     "환불은 접수 확인 후 결제 수단으로 영업일 기준 3~5일 안에 처리됩니다."),
    ("P-03", "배송 기간",
     "배송은 결제 후 2~3 영업일이 걸리며 제주·도서산간 지역은 1~2일 더 걸립니다."),
    ("P-04", "반품 배송비",
     "단순 변심 반품은 왕복 배송비 5,000원을 고객이 부담합니다. 불량 상품 반품은 무료입니다."),
    ("P-05", "포인트 적립과 사용",
     "포인트는 배송 완료 후 7일에 적립되고 1,000점부터 사용할 수 있습니다."),
    ("P-06", "비밀번호 재설정",
     "비밀번호 찾기에서 이메일로 받은 인증코드(10분 유효)로 비밀번호를 재설정합니다."),
    ("P-07", "상담원 연결 시간",
     "상담 가능 시간은 평일 09:00~18:00이며 점심시간 12:00~13:00에는 연결이 지연될 수 있습니다."),
]

SYSTEM_PROMPT = (
    "당신은 쇼핑몰 정책 안내원입니다. 질문에 답하기 전에 반드시 search_policy 도구로 정책 문서를 검색하세요. "
    "검색 결과에 있는 내용만 근거로 한국어로 간결하게 답하고, 문장 끝에 [P-01] 형식의 문서 ID 를 붙이세요. "
    "검색 결과에 관련 문서가 없으면 추측하지 말고 '제공된 문서에서 해당 내용을 찾지 못했습니다.'라고 답하세요."
)

IN_DOMAIN_Q = "환불은 며칠 이내에 가능한가요?"
OUT_OF_DOMAIN_Q = "회사 주가 전망은 어떻게 되나요?"


# ══════════════════════════════════════════════════════════════════
# 1. 임베딩 + InMemoryVectorStore
# ══════════════════════════════════════════════════════════════════
def build_vectorstore():
    """문서 7건을 임베딩해 InMemoryVectorStore 에 담는다.

    HashingEmbeddings: 외부 임베딩 API 없이 동작하는 해싱 임베딩.
    실제 서비스에서는 아래처럼 그대로 바꿔 끼우면 된다:
        from langchain_openai import OpenAIEmbeddings
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    """
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import InMemoryVectorStore

    class HashingEmbeddings(Embeddings):
        """단어 + 한글 2-gram + 영문 3-gram 을 1024차원 벡터에 해시해 넣는 가벼운 임베딩."""

        def __init__(self, dim: int = 1024) -> None:
            self.dim = dim

        def _vec(self, text: str) -> list[float]:
            vec = [0.0] * self.dim
            tokens = re.findall(r"[가-힣A-Za-z0-9]+", text.lower())
            features: list[str] = []
            for token in tokens:
                features.append(token)
                if re.match(r"[가-힣]+", token) and len(token) >= 2:
                    features.extend(token[i:i + 2] for i in range(len(token) - 1))
                elif re.match(r"[a-z]+", token) and len(token) >= 3:
                    features.extend(token[i:i + 3] for i in range(len(token) - 2))
            for feature in features:
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[index] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            return [v / norm for v in vec]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._vec(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return self._vec(text)

    store = InMemoryVectorStore(embedding=HashingEmbeddings(dim=1024))
    # 제목을 앞에 붙여 임베딩하면 검색이 훨씬 안정적이다(제목 단어가 강한 힌트).
    docs = [Document(page_content=f"{title}. {text}", metadata={"id": doc_id, "title": title})
            for doc_id, title, text in DOCUMENTS]
    store.add_documents(docs, ids=[doc_id for doc_id, _, _ in DOCUMENTS])
    return store


def build_search_tool(store, min_score: float = MIN_SCORE):
    """검색기를 @tool 로 감싼다 — LLM 은 query 문자열만 정해서 이 도구를 호출한다."""
    from langchain_core.tools import tool

    @tool
    def search_policy(query: str) -> str:
        """쇼핑몰 정책 문서(환불 기간·환불 처리·배송 기간·반품 배송비·포인트·비밀번호·상담 시간)를 검색해 근거를 돌려준다."""
        results = store.similarity_search_with_score(query, k=3)
        hits = [(doc, score) for doc, score in results if score >= min_score]
        if not hits:
            best = f"{results[0][1]:.3f}" if results else "0.000"
            return f"관련 문서를 찾지 못했습니다. (최고 유사도 {best} < 기준 {min_score:.2f}) 근거가 없으면 모른다고 답하세요."
        lines = []
        for doc, score in hits:
            meta = doc.metadata
            lines.append(f"[{meta.get('id')} {meta.get('title')}] (유사도 {score:.3f})\n{doc.page_content}")
        return "\n\n".join(lines)

    return search_policy


# ══════════════════════════════════════════════════════════════════
# 2. LangGraph RAG 에이전트 — agent ⇄ tools 순환
# ══════════════════════════════════════════════════════════════════
def build_rag_agent(model, store=None, min_score: float = MIN_SCORE):
    from typing import Annotated, TypedDict
    from langchain_core.messages import AnyMessage, SystemMessage
    from langgraph.graph import StateGraph, START
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode, tools_condition

    store = store or build_vectorstore()
    search_tool = build_search_tool(store, min_score)
    model_with_tools = model.bind_tools([search_tool])

    class RAGState(TypedDict):
        messages: Annotated[list[AnyMessage], add_messages]

    def agent_node(state: RAGState) -> dict:
        ai = model_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [ai]}

    g = StateGraph(RAGState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode([search_tool]))
    g.add_edge(START, "agent")
    # agent 가 tool_calls 를 냈으면 tools 로, 없으면 END 로 (tools_condition 기본 동작)
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


# ══════════════════════════════════════════════════════════════════
# 3. 데모 실행
# ══════════════════════════════════════════════════════════════════
def run_demo(model, question: str = IN_DOMAIN_Q) -> int:
    sep = "─" * 72
    print("═" * 72)
    print("  10장 실습 04 — LangGraph RAG 에이전트 (InMemoryVectorStore + 검색 @tool)")
    print("═" * 72)
    store = build_vectorstore()
    print(f"  지식 문서: {len(DOCUMENTS)}건 / 검색 하한선 MIN_SCORE={MIN_SCORE}")
    for doc_id, title, _ in DOCUMENTS:
        print(f"    · {doc_id} {title}")
    print(sep)

    # ── [1] 검색기 단독 확인 (LLM 없이) ───────────────────────────
    print("[1] 검색기 단독 확인 — similarity_search_with_score(query, k=3)")
    for q in [IN_DOMAIN_Q, OUT_OF_DOMAIN_Q]:
        res = store.similarity_search_with_score(q, k=3)
        print(f"  Q: {q}")
        for doc, score in res:
            mark = "hit" if score >= MIN_SCORE else "기준 미만"
            print(f"    {doc.metadata['id']} {doc.metadata['title']:<14} score={score:.3f}  {mark}")
    print(sep)

    # ── [2] 에이전트 1 — 도메인 질문 (도구 호출 → 근거 인용) ───────
    print("[2] 에이전트 실행 ① — 도메인 질문: 검색 도구 호출 → ToolMessage → 근거 인용 답변")
    print(f"    질문: {question}")
    agent = build_rag_agent(model, store)
    result = agent.invoke({"messages": [{"role": "user", "content": question}]},
                          config={"recursion_limit": 12})
    print_message_trace(result["messages"])
    print("  [최종 답변]:", str(result["messages"][-1].content)[:400])
    print(sep)

    # ── [3] 에이전트 2 — 도메인 밖 질문 (근거 없음 → 거절) ────────
    print("[3] 에이전트 실행 ② — 도메인 밖 질문: 검색 결과 '관련 문서 없음' → 근거 기반 거절")
    print(f"    질문: {OUT_OF_DOMAIN_Q}")
    result2 = agent.invoke({"messages": [{"role": "user", "content": OUT_OF_DOMAIN_Q}]},
                           config={"recursion_limit": 12})
    print_message_trace(result2["messages"])
    print("  [최종 답변]:", str(result2["messages"][-1].content)[:400])
    print(sep)
    print("실제 LLM 호출 순서 (도메인 질문 1개 기준):")
    print("  1) agent 노드: model_with_tools.invoke([System, HumanQuestion])")
    print("     → LLM 응답: AIMessage(content='', tool_calls=[{'name':'search_policy','args':{'query':'환불 기간 14일'}}])")
    print("  2) tools 노드(ToolNode): search_policy 실행 → InMemoryVectorStore 코사인 검색 top-3")
    print("     → ToolMessage(content='[P-01 환불 및 반품 기간] (유사도 0.28)\\n제품을 받은 날로부터 14일 이내…')")
    print("  3) agent 노드: ToolMessage 를 포함해 다시 LLM 호출")
    print("     → 최종 AIMessage(content='수령 후 14일 이내 미개봉이면 전액 환불 가능합니다. [P-01]')")
    print("  ※ 임베딩을 OpenAIEmbeddings 로 바꾸면 검색 품질이 올라가지만, 이 예제는 별도 임베딩 키 없이도 검색이 동작합니다.")
    return 0


# ══════════════════════════════════════════════════════════════════
# 4. CLI
# ══════════════════════════════════════════════════════════════════
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="10장 04: LangGraph RAG 에이전트")
    p.add_argument("--provider", choices=["openai", "anthropic", "deepseek", "ollama"], default=None)
    p.add_argument("--question", default=IN_DOMAIN_Q)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model, exit_code = prepare_model(args.provider, extra_packages=["numpy"])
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
