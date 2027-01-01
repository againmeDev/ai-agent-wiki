# AI Agent 만들기 — 위키독스 예제 코드

위키독스 책 **〈AI Agent 만들기〉** 의 장별 실습 예제 코드입니다.

- 책 본문: https://wikidocs.net/book/22801
- 이 저장소: https://github.com/againmeDev/ai-agent-wiki

1장부터 9장까지는 1장의 공통 모듈 `llm_client.py` 하나로 OpenAI · Anthropic · DeepSeek · Ollama 를 같은 함수로 호출하고, 10장부터는 실제 LangChain · LangGraph · MCP · FastAPI SSE 코드로 실습합니다.

## 설치

예제는 `list[dict]`, `str | None` 같은 타입 힌트를 쓰므로 **Python 3.10 이상**이 필요합니다.

```bash
git clone https://github.com/againmeDev/ai-agent-wiki.git
cd ai-agent-wiki

python3 -m venv .venv
source .venv/bin/activate        # macOS · Linux
# .venv\Scripts\activate         # Windows

pip install --upgrade pip
pip install -r requirements.txt
```

1~9장만 실행한다면 `openai`, `anthropic`, `python-dotenv` 세 패키지만 있으면 됩니다. 10장은 `requirements.txt` 전체가 필요합니다.

## `.env` 설정

실행할 장의 폴더(`ch01/` ~ `ch10/`)에 `.env` 파일을 두고 아래 항목 중 **사용할 제공자 한 곳만** 채웁니다. 나머지는 비워 둡니다. `.env.example` 을 복사해 채우면 편합니다.

```bash
cp .env.example ch01/.env
```

```ini
# 사용할 제공자: openai | anthropic | deepseek | ollama  (비워 두면 채워진 키로 자동 결정)
LLM_PROVIDER=

# ── OpenAI ──
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini

# ── Anthropic ──
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-sonnet-4-5

# ── DeepSeek (OpenAI 호환 API) ──
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com

# ── Ollama (내 PC 로컬 — API 키 없음) ──
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

- **DeepSeek 기본 모델은 `deepseek-flash`** 이고, 더 큰 모델로 `deepseek-v4-pro` 가 있습니다(`DEEPSEEK_MODEL=deepseek-v4-pro`).
- DeepSeek 은 `thinking` 모드가 기본으로 켜져 있어 `temperature` 가 무시됩니다. 예제 코드는 `extra_body={"thinking": {"type": "disabled"}}` 로 non-thinking 모드를 명시합니다.
- Ollama 는 `--provider ollama` 또는 `LLM_PROVIDER=ollama` 로 명시해야 선택됩니다.
- 10장의 선택 항목(LangSmith 추적, MCP 서버 지정)은 `.env.example` 아래쪽 주석을 참고하세요.
- **`.env` 는 절대 커밋하지 마세요.** `.gitignore` 에 들어 있습니다.

API 키 발급:

- OpenAI: https://platform.openai.com/api-keys
- Anthropic: https://console.anthropic.com/settings/keys
- DeepSeek: https://platform.deepseek.com/api_keys
- Ollama(로컬 실행): https://ollama.com

## 장별 폴더와 실행 파일

각 장의 폴더에서 아래 파일을 실행합니다. 루트의 `llm_client.py` 하나가 1~9장의 공통 모듈이며, 각 실행 스크립트가 루트 파일을 import합니다. `.env` 는 루트에 두고, 10장은 LangChain 전용 `ch10/lc_common.py` 를 사용합니다.

| 장 | 주제 | 폴더 | 실행 파일 |
|---|---|---|---|
| 1장 | LLM 호출과 스트리밍 | [`ch01/`](./ch01) | `01_basic_call.py`, `02_streaming.py` |
| 2장 | 정해진 형식으로 답 받기 (Structured Output) | [`ch02/`](./ch02) | `structured_output.py` |
| 3장 | 도구 쓰기와 생각-행동 반복 (Tool Calling & ReAct) | [`ch03/`](./ch03) | `tool_registry.py`, `manual_react.py`, `tool_llm.py`(공통 모듈), `native_tool_agent.py` |
| 4장 | 중간에 끼어들어 다듬기 (LangChain 미들웨어) | [`ch04/`](./ch04) | `middleware_demo.py` |
| 5장 | 내 문서 찾아 답하기 (RAG 기초) | [`ch05/`](./ch05) | `simple_rag.py` |
| 6장 | 흐름을 그래프로 그리기 (LangGraph 기초) | [`ch06/`](./ch06) | `state_graph_demo.py` |
| 7장 | 기억하기와 사람 확인 (메모리 & HITL) | [`ch07/`](./ch07) | `07_memory_hitl.py` |
| 8장 | 여러 에이전트 협업하기 (Supervisor & Handoff) | [`ch08/`](./ch08) | `08_supervisor.py`, `08_handoff.py` |
| 9장 | 하나의 앱으로 합치기 (캡스톤 프로젝트) | [`ch09/`](./ch09) | `09_support_agent.py` |
| 10장 | 실전 프레임워크 총정리 (LangChain · LangGraph · MCP · FastAPI SSE) | [`ch10/`](./ch10) | `lc_common.py`(공통 모듈), `01_langchain_tools_agent.py` ~ `07_fastapi_streaming_server.py` |

## 실행 예시

1~9장:

```bash
cd ch01
python3 01_basic_call.py
python3 02_streaming.py
```

```bash
cd ch03
python3 tool_registry.py
python3 manual_react.py
python3 native_tool_agent.py
```

```bash
cd ch09
python3 09_support_agent.py                              # 미리 적어 둔 7턴 시나리오 자동 실행
python3 09_support_agent.py --interactive                # 직접 입력하며 대화
python3 09_support_agent.py --memory-file ./my_memory.json
```

10장:

```bash
cd ch10
python3 01_langchain_tools_agent.py                      # LangChain 기본
python3 02_langgraph_state_graph.py                      # LangGraph 핵심
python3 03_langgraph_memory_hitl.py                      # 메모리 · HITL · Time Travel
python3 04_langgraph_rag_agent.py                        # RAG 에이전트
python3 05_langgraph_multi_agent.py                      # 멀티 에이전트
python3 06_mcp_integration.py                            # MCP 연동
python3 07_fastapi_streaming_server.py --port 8000       # FastAPI + SSE (http://127.0.0.1:8000)

# 제공자 바꾸기
python3 01_langchain_tools_agent.py --provider deepseek
python3 01_langchain_tools_agent.py --provider ollama
```

## 저장소 구성

```text
ai-agent-wiki/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── ch01/ … ch10/     # 장별 예제 코드 (.py)
```

- 예제 코드는 위키독스 책의 장별 원고에서 추출한 전체 실행 파일입니다.
- 각 장 폴더에는 설명 문서(`.md`)를 두지 않았습니다. 설명은 책 본문(https://wikidocs.net/book/22801)을 봅니다.
- 라이선스·문의: Choi Sung-Ho (againme.dev@gmail.com)
