"""10장 공통 모듈 — lc_common.py

10장의 모든 예제가 함께 쓰는 것: 같은 폴더 .env 읽기, 패키지·키 점검, 제공자별 채팅 모델 만들기.

    from lc_common import prepare_model

    model, exit_code = prepare_model(args.provider)   # model 이 None 이면 안내를 출력하고 정상 종료
"""
import importlib.util
import json
import os
import socket
from pathlib import Path
from urllib.parse import urlparse

ENV_PATH = Path(__file__).resolve().parent / ".env"
GUIDE_MARK = "[10장 안내]"

BASE_PACKAGES = ["langchain", "langchain_core", "pydantic"]
PROVIDER_PACKAGES = {
    "openai": ("langchain_openai", "OPENAI_API_KEY", "gpt-4o-mini"),
    "anthropic": ("langchain_anthropic", "ANTHROPIC_API_KEY", "claude-sonnet-4-5"),
    "deepseek": ("langchain_openai", "DEEPSEEK_API_KEY", "deepseek-flash"),  # OpenAI 호환 API → langchain-openai 재사용
    "ollama": ("langchain_ollama", None, "llama3.2"),
}


def load_env_file(path: Path = ENV_PATH) -> None:
    """같은 폴더의 .env 를 환경변수에 채운다. (이미 설정된 값은 덮어쓰지 않는다)"""
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(path, override=False)
        return
    except ImportError:
        pass
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def missing_packages(names: list[str]) -> list[str]:
    return [name for name in names if importlib.util.find_spec(name) is None]


def port_open(base_url: str) -> bool:
    parsed = urlparse(base_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=0.8):
            return True
    except OSError:
        return False


def print_guide(reason: str, extra: list[str] | None = None) -> int:
    print(GUIDE_MARK, reason)
    print()
    print("  이 예제는 실제 LangChain/LangGraph 패키지와 실제 LLM 이 필요합니다.")
    print("  1) 패키지 설치 : pip install -r requirements.txt")
    print("  2) API 키 설정 : 같은 폴더 .env 에 OPENAI_API_KEY(또는 ANTHROPIC_API_KEY / DEEPSEEK_API_KEY) 입력")
    print("  3) 무료 로컬 LLM: ollama serve & ollama pull llama3.2  →  --provider ollama")
    print("  4) DeepSeek     : DEEPSEEK_API_KEY 입력 후 --provider deepseek  (기본 모델 deepseek-flash)")
    for line in extra or []:
        print("  ·", line)
    print()
    print("  지금은 아무것도 실행하지 않고 안내만 출력한 뒤 정상 종료합니다.")
    return 0


def resolve_provider(cli_provider: str | None) -> str | None:
    """--provider > .env 의 LLM_PROVIDER > API 키 자동 감지 순서."""
    chosen = (cli_provider or os.getenv("LLM_PROVIDER") or "").strip().lower()
    if chosen in PROVIDER_PACKAGES:
        return chosen
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        return "anthropic"
    if os.getenv("DEEPSEEK_API_KEY", "").strip():
        return "deepseek"
    return None          # Ollama 는 --provider ollama 또는 LLM_PROVIDER=ollama 로 명시해야 고른다


def _build_deepseek_model():
    """DeepSeek — OpenAI 호환 API 이므로 ChatOpenAI 에 base_url 만 바꿔 쓴다.

    - 기본 모델 deepseek-flash (더 큰 모델은 .env 에 DEEPSEEK_MODEL=deepseek-v4-pro)
    - thinking 모드가 기본 ON 이라 꺼 준다: temperature=0·도구 호출 강제가 그대로 동작한다.
    - DeepSeek 은 response_format=json_schema 대신 tool-calling 으로 구조화 출력을 하므로
      with_structured_output 의 기본 방식을 function_calling 으로 바꾼다.
    - parallel_tool_calls 는 DeepSeek 에 없는 파라미터라 disabled_params 로 뺀다.
    """
    from langchain_openai import ChatOpenAI

    class ChatDeepSeek(ChatOpenAI):
        def with_structured_output(self, schema=None, *, method="function_calling", **kwargs):
            return super().with_structured_output(schema, method=method, **kwargs)

    return ChatDeepSeek(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=0,
        extra_body={"thinking": {"type": "disabled"}},
        disabled_params={"parallel_tool_calls": None},
    )


def build_chat_model(provider: str):
    """제공자별 채팅 모델을 만든다. (실제 호출은 invoke/stream 시점에 일어난다)"""
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"), temperature=0)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
        )
    if provider == "deepseek":
        return _build_deepseek_model()
    raise ValueError(f"지원하지 않는 provider: {provider}")


def prepare_model(cli_provider: str | None = None, extra_packages: list[str] | None = None):
    """(model, None) 또는 (None, exit_code=0) 을 돌려준다.

    패키지·키·Ollama 서버가 없으면 안내를 출력하고 exit_code 0 을 돌려준다.
    """
    load_env_file()
    missing = missing_packages(BASE_PACKAGES + (extra_packages or []))
    if missing:
        return None, print_guide(f"필요한 패키지가 없습니다: {', '.join(missing)}")
    provider = resolve_provider(cli_provider)
    if provider is None:
        return None, print_guide(
            "사용할 LLM 제공자가 설정되지 않았습니다. (OPENAI_API_KEY / ANTHROPIC_API_KEY / DEEPSEEK_API_KEY 없음)"
        )
    pkg, key_env, _ = PROVIDER_PACKAGES[provider]
    if missing_packages([pkg]):
        return None, print_guide(f"{provider} 제공자 패키지가 없습니다: {pkg}", [f"pip install {pkg}"])
    if key_env and not os.getenv(key_env, "").strip():
        return None, print_guide(f"{provider} API 키({key_env})가 비어 있습니다.")
    if provider == "ollama" and not port_open(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")):
        return None, print_guide("Ollama 서버에 연결할 수 없습니다.", ["먼저 `ollama serve` 를 실행하세요."])
    return build_chat_model(provider), None


def print_message_trace(messages) -> None:
    """대화 메시지 목록을 한 줄씩 찍는다. (HumanMessage · AIMessage(tool_calls) · ToolMessage …)"""
    for i, msg in enumerate(messages, 1):
        kind = msg.__class__.__name__
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        name = getattr(msg, "name", None)
        label = f"{kind}({name})" if name else kind
        print(f"    [{i}] {label:<22} {content[:150]!r}")
        for tc in getattr(msg, "tool_calls", None) or []:
            args = json.dumps(tc.get("args", {}), ensure_ascii=False)
            print(f"        ↳ tool_call: {tc.get('name')}({args})")
