"""10장 실습 06 — MCP 연동: langchain-mcp-adapters → LangGraph 에이전트 (06_mcp_integration.py)

실행: python3 06_mcp_integration.py   (준비: 같은 폴더에 lc_common.py 와 .env, langchain-mcp-adapters·mcp)
배우는 것: MultiServerMCPClient.get_tools() 로 MCP 도구를 LangChain 도구로 변환해 create_agent 에 붙이기 ·
          client.session() + load_mcp_tools 로 세션 재사용 · stdio MCP 서버(실습용 수학 서버) 띄우기
"""
import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from lc_common import prepare_model, print_message_trace

QUESTION = "MCP 도구로 (3 + 5) × 12 를 계산해 주세요. 계산 단계를 도구로 직접 수행하세요."

# 기본 실습용 MCP 서버 (mcp 패키지의 FastMCP). 필요하면 --mcp-server 파일 경로로 바꾼다.
DEMO_MATH_SERVER = '''\
"""10장 실습용 최소 MCP 서버 — stdio 로 실행된다."""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("ch10-math-demo", log_level="WARNING")


@mcp.tool()
def add(a: float, b: float) -> float:
    """두 수를 더한다."""
    return a + b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """두 수를 곱한다."""
    return a * b


if __name__ == "__main__":
    mcp.run(transport="stdio")
'''


# ══════════════════════════════════════════════════════════════════
# 1. MCP 서버 설정 — 기본은 임시 수학 MCP 서버(stdio), 또는 env/인자로 교체
# ══════════════════════════════════════════════════════════════════
def build_mcp_configs(cli_server: str | None = None) -> tuple[dict, Path | None]:
    """MCP 서버 설정 딕셔너리와 (임시로 만든 경우) 그 파일 경로를 돌려준다."""
    if cli_server:
        server_path = Path(cli_server).resolve()
        return {"math": {"command": sys.executable, "args": [str(server_path)], "transport": "stdio"}}, None

    raw = os.getenv("MCP_SERVERS_JSON", "").strip()
    if raw:
        try:
            configs = json.loads(raw)
            if isinstance(configs, dict) and configs:
                return configs, None
        except json.JSONDecodeError as exc:
            print(f"[경고] MCP_SERVERS_JSON 파싱 실패({exc}) → 기본 실습 서버를 사용합니다.")

    tmpdir = Path(tempfile.mkdtemp(prefix="ch10_mcp_"))
    server_file = tmpdir / "math_server.py"
    server_file.write_text(DEMO_MATH_SERVER, encoding="utf-8")
    configs = {
        "math": {
            "command": sys.executable,          # 지금 가상환경의 python 으로 MCP 서버를 띄운다
            "args": [str(server_file)],
            "transport": "stdio",
        },
        # 실제 서비스(HTTP) MCP 서버를 붙이는 예:
        # "weather": {"url": "http://localhost:8000/mcp", "transport": "streamable_http"},
    }
    return configs, server_file


# ══════════════════════════════════════════════════════════════════
# 2. 에이전트 구성 — MCP 도구를 LangGraph 에이전트에 그대로 붙인다
# ══════════════════════════════════════════════════════════════════
def build_agent(model, tools):
    from langchain.agents import create_agent
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=(
            "당신은 도구를 사용해 정확히 계산하는 비서입니다. 계산은 반드시 제공된 도구를 호출해 수행하고, "
            "도구 결과에 있는 숫자만으로 한국어로 간결하게 답하세요."
        ),
    )


def _tool_arg_names(tool_obj) -> list[str]:
    """LangChain 도구의 인자 이름 목록 (Pydantic 모델 또는 dict 스키마 모두 처리)."""
    schema = getattr(tool_obj, "args_schema", None)
    if hasattr(schema, "model_fields"):
        return list(schema.model_fields.keys())
    if hasattr(schema, "model_json_schema"):
        return list(schema.model_json_schema().get("properties", {}).keys())
    if isinstance(schema, dict):
        return list(schema.get("properties", {}).keys())
    return []


# ══════════════════════════════════════════════════════════════════
# 3. 데모 실행 (async — MCP 클라이언트가 비동기)
# ══════════════════════════════════════════════════════════════════
async def run_demo(model, cli_server: str | None = None) -> int:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    sep = "─" * 72
    print("═" * 72)
    print("  10장 실습 06 — MCP(Model Context Protocol) 연동 → LangGraph 에이전트")
    print("═" * 72)

    configs, temp_server = build_mcp_configs(cli_server)
    print("[1] MCP 서버 설정")
    for name, cfg in configs.items():
        transport = cfg.get("transport", "stdio")
        target = cfg.get("url") or f"{cfg.get('command')} {' '.join(cfg.get('args', []))}"
        print(f"    · {name:<8} transport={transport:<16} {target}")
    print(sep)

    try:
        # ── [2] MCP 서버 연결 → 도구 목록 ─────────────────────────
        print("[2] MultiServerMCPClient → get_tools() 로 MCP 도구를 LangChain 도구로 변환")
        client = MultiServerMCPClient(configs)
        tools = await client.get_tools()
        print(f"    변환된 도구 {len(tools)}개:")
        for t in tools:
            props = _tool_arg_names(t)
            print(f"    · {t.name:<12} args={props}  desc={(t.description or '')[:70]!r}")
        print(sep)

        # ── [3] 에이전트에 MCP 도구를 붙여 실행 ───────────────────
        print("[3] create_agent(model, tools=mcp_tools) → 실제 LLM 이 MCP 도구를 골라 호출")
        print(f"    질문: {QUESTION}")
        agent = build_agent(model, tools)
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": QUESTION}]},
            config={"recursion_limit": 15},
        )
        print_message_trace(result["messages"])
        final = result["messages"][-1].content
        print("  [최종 답변]:", str(final)[:300])
        print(sep)

        # ── [4] 세션 재사용 패턴 (호출이 많을 때 권장) ─────────────
        print("[4] 세션 재사용 — async with client.session(name) + load_mcp_tools(session)")
        from langchain_mcp_adapters.tools import load_mcp_tools
        first_server = next(iter(configs))
        async with client.session(first_server) as session:
            session_tools = await load_mcp_tools(session)
            print(f"    '{first_server}' 세션에서 도구 {len(session_tools)}개 로드: {[t.name for t in session_tools]}")
            if session_tools:
                sample = session_tools[0]
                sample_args = {k: 3 for k in _tool_arg_names(sample)}
                if sample_args:
                    out = await sample.ainvoke(sample_args)
                    print(f"    직접 호출 {sample.name}({sample_args}) → {out!r}")
        print(sep)
        print("실제 LLM 호출 순서:")
        print("  1) MCP 서버(math) 프로세스 시작 → initialize → tools/list 로 add, multiply 스키마 수신")
        print("  2) create_agent 가 그 도구들을 LLM tools 로 바인딩")
        print("  3) LLM: tool_calls=[{name:'add', args:{a:3, b:5}}] → MCP tools/call → content=[{type:'text', text:'8.0'}]")
        print("  4) ToolMessage(content=[{type:'text', text:'8.0'}]) → LLM: tool_calls=[{name:'multiply', args:{a:8, b:12}}] → '96.0'")
        print("  5) 최종 AIMessage(content='(3 + 5) × 12 = 96 입니다.') — 모델·표현에 따라 조금 다를 수 있음")
        return 0
    finally:
        if temp_server is not None:
            shutil.rmtree(temp_server.parent, ignore_errors=True)


# ══════════════════════════════════════════════════════════════════
# 4. CLI
# ══════════════════════════════════════════════════════════════════
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="10장 06: MCP 연동 LangGraph 에이전트")
    p.add_argument("--provider", choices=["openai", "anthropic", "deepseek", "ollama"], default=None)
    p.add_argument("--mcp-server", default=None,
                   help="stdio 로 띄울 MCP 서버 파이썬 파일 경로 (기본: 실습용 수학 MCP 서버)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model, exit_code = prepare_model(args.provider, extra_packages=["langchain_mcp_adapters", "mcp"])
    if model is None:
        return exit_code or 0
    try:
        return asyncio.run(run_demo(model, args.mcp_server))
    except Exception as exc:
        print(f"[실행 오류] {type(exc).__name__}: {exc}")
        print("  · 키/네트워크/모델 이름과 MCP 서버 설정을 확인해 보세요.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
