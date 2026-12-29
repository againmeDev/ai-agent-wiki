"""10장 실습 07 — FastAPI + SSE 스트리밍 서버 (07_fastapi_streaming_server.py)

실행: python3 07_fastapi_streaming_server.py --port 8000   (준비: 같은 폴더에 lc_common.py 와 .env, fastapi·uvicorn)
배우는 것: StreamingResponse(text/event-stream) 로 SSE 보내기 ·
          astream(stream_mode=["updates", "messages"], version="v2") 로 노드 진행과 토큰 조각 받기 ·
          thread_id 별 대화 기억(checkpointer) · GET / 의 최소 웹 클라이언트
"""
import argparse
import json

from lc_common import prepare_model

INDEX_HTML = """<!doctype html>
<html lang="ko">
<head><meta charset="utf-8"><title>10장 · LangGraph SSE</title>
<style>body{font-family:system-ui,sans-serif;max-width:760px;margin:24px auto;padding:0 12px}
textarea{width:100%;font-size:16px}pre{background:#f4f4f4;padding:12px;white-space:pre-wrap;min-height:120px}
input,button{font-size:15px;padding:4px 8px}</style></head>
<body>
<h2>10장 · LangGraph SSE 스트리밍 실습</h2>
<p>질문을 입력하고 전송하면 <code>POST /chat/stream</code> 으로부터 토큰이 실시간으로 흘러옵니다.</p>
<textarea id="msg" rows="3">USD 환율 알려줘</textarea><br><br>
thread_id <input id="tid" value="web-1"> <button onclick="send()">전송</button>
<pre id="out"></pre>
<script>
async function send() {
  const out = document.getElementById('out');
  out.textContent = '';
  const res = await fetch('/chat/stream', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({message: document.getElementById('msg').value,
                          thread_id: document.getElementById('tid').value})
  });
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, {stream: true});
    const parts = buffer.split('\\n\\n');
    buffer = parts.pop();
    for (const part of parts) {
      const ev = (part.match(/^event: (.*)$/m) || [])[1];
      const data = (part.match(/^data: (.*)$/m) || [])[1];
      if (!data) continue;
      const payload = JSON.parse(data);
      if (ev === 'token') out.textContent += payload.content;
      else if (ev === 'updates') out.textContent += '\\n[step] ' + payload.node + '\\n';
      else if (ev === 'done') out.textContent += '\\n[완료]';
      else if (ev === 'error') out.textContent += '\\n[오류] ' + payload.message;
    }
  }
}
</script>
</body>
</html>
"""


# ══════════════════════════════════════════════════════════════════
# 1. 에이전트 그래프 — 도구 1개 + thread_id 대화 기억
# ══════════════════════════════════════════════════════════════════
def build_graph(model):
    from langchain.agents import create_agent
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver

    @tool
    def get_exchange_rate(currency: str) -> str:
        """통화 코드(USD, JPY, EUR)의 원화 환율(예시 값)을 돌려준다."""
        rates = {"USD": 1380.0, "JPY": 9.1, "EUR": 1490.0}
        code = currency.strip().upper()
        rate = rates.get(code)
        if rate is None:
            return f"지원하지 않는 통화 코드: {currency} (USD, JPY, EUR 중 하나)"
        return f"1 {code} = {rate:,.1f} KRW (예시 값)"

    return create_agent(
        model=model,
        tools=[get_exchange_rate],
        system_prompt=(
            "당신은 간결하게 답하는 금융 도우미입니다. 환율·환전 질문은 반드시 get_exchange_rate 도구로 확인하고, "
            "도구 결과에 있는 숫자만 사용해 두 문장 이내로 한국어로 답하세요."
        ),
        checkpointer=InMemorySaver(),
    )


def _chunk_text(chunk) -> str:
    """AIMessageChunk.content 에서 텍스트만 꺼낸다(str 또는 content blocks 리스트)."""
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in ("text", "text_delta"):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


# ══════════════════════════════════════════════════════════════════
# 2. SSE 스트림 생성기 — astream(stream_mode=["updates", "messages"])
# ══════════════════════════════════════════════════════════════════
def sse_event(event: str, data) -> str:
    """SSE 한 이벤트: 'event: 이름\\ndata: JSON\\n\\n'"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_agent_sse(graph, message: str, thread_id: str):
    """LangGraph 그래프를 비동기 스트리밍해 SSE 문자열을 하나씩 yield 하는 제너레이터."""
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [{"role": "user", "content": message}]}
    try:
        async for part in graph.astream(
            inputs, config=config, stream_mode=["updates", "messages"], version="v2"
        ):
            part_type = part.get("type")
            if part_type == "messages":
                chunk, metadata = part["data"]
                node = metadata.get("langgraph_node", "")
                text = _chunk_text(chunk)
                if text and node != "tools":  # 도구 메시지는 토큰으로 보내지 않는다
                    yield sse_event("token", {"content": text, "node": node})
            elif part_type == "updates":
                for node, update in part["data"].items():
                    keys = sorted(update.keys()) if isinstance(update, dict) else []
                    yield sse_event("updates", {"node": node, "keys": keys})
        yield sse_event("done", {"thread_id": thread_id})
    except Exception as exc:  # 스트림 도중 오류도 SSE 이벤트로 프론트에 전달
        yield sse_event("error", {"message": f"{type(exc).__name__}: {exc}"})


# ══════════════════════════════════════════════════════════════════
# 3. FastAPI 앱
# ══════════════════════════════════════════════════════════════════
def create_app(graph):
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, StreamingResponse
    from pydantic import BaseModel, Field

    app = FastAPI(title="10장 · LangGraph SSE server", version="1.0")

    class ChatRequest(BaseModel):
        message: str = Field(description="사용자 질문")
        thread_id: str = Field(default="default", description="대화 스레드 ID (대화 기억 단위)")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return INDEX_HTML

    @app.post("/chat/stream")
    async def chat_stream(req: ChatRequest):
        return StreamingResponse(
            stream_agent_sse(graph, req.message, req.thread_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",  # nginx 프록시 버퍼링 끄기
            },
        )

    @app.get("/threads/{thread_id}")
    async def thread_state(thread_id: str) -> dict:
        snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        messages = snapshot.values.get("messages", []) if snapshot and snapshot.values else []
        return {"thread_id": thread_id, "messages": len(messages)}

    return app


# ══════════════════════════════════════════════════════════════════
# 4. CLI — 서버 실행
# ══════════════════════════════════════════════════════════════════
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="10장 07: FastAPI + SSE LangGraph 서버")
    p.add_argument("--provider", choices=["openai", "anthropic", "deepseek", "ollama"], default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model, exit_code = prepare_model(args.provider, extra_packages=["fastapi", "uvicorn"])
    if model is None:
        return exit_code or 0
    try:
        import uvicorn
        graph = build_graph(model)
        app = create_app(graph)
    except Exception as exc:
        print(f"[실행 오류] {type(exc).__name__}: {exc}")
        return 1

    base = f"http://{args.host}:{args.port}"
    print("═" * 72)
    print("  10장 실습 07 — FastAPI + SSE LangGraph 서버 시작")
    print("═" * 72)
    print(f"  웹 데모        : {base}/")
    print(f"  헬스 체크      : GET  {base}/health")
    print(f"  스레드 상태    : GET  {base}/threads/web-1")
    print(f"  스트리밍 채팅  : POST {base}/chat/stream")
    print("  curl 예시:")
    print(f"    curl -N -X POST {base}/chat/stream -H 'Content-Type: application/json' \\")
    print("         -d '{\"message\": \"USD 환율 알려줘\", \"thread_id\": \"web-1\"}'")
    print("─" * 72)
    print("  SSE 이벤트: updates(노드 진행) · token(토큰) · done(완료) · error(오류)")
    print("  종료: Ctrl+C")
    print("═" * 72)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    except Exception as exc:
        print(f"[실행 오류] 서버를 시작하지 못했습니다: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
