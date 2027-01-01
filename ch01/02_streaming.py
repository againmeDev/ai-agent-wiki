"""1장 실습 2 — 스트리밍 호출 (02_streaming.py)

실행:
    python3 02_streaming.py

하는 일:
  stream_llm() 이 조각을 하나씩 내보낼 때마다 화면에 바로 찍고,
  첫 조각까지 걸린 시간(TTFT)과 전체 완료 시간, 조각 수를 잰다.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_client import resolve_model, resolve_provider, stream_llm

SYSTEM_PROMPT = "당신은 친절한 AI 튜터입니다. 핵심만 한국어로 답하세요."
QUESTION = "스트리밍 응답이 일반 응답과 무엇이 다른지 다섯 문장으로 설명해 주세요."


def main() -> None:
    provider = resolve_provider()
    print(f"사용할 제공자: {provider} (model: {resolve_model(provider)})")
    print(f"질문: {QUESTION}\n")
    print("응답> ", end="", flush=True)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": QUESTION},
    ]

    started = time.perf_counter()
    ttft: float | None = None
    pieces: list[str] = []

    for piece in stream_llm(messages, temperature=0.3, max_tokens=512):
        if ttft is None:                    # 첫 조각이 도착한 순간
            ttft = time.perf_counter() - started
        pieces.append(piece)
        print(piece, end="", flush=True)    # flush=True: 버퍼에 쌓지 말고 즉시 출력

    total_seconds = time.perf_counter() - started
    print("\n")

    if ttft is None:
        print("응답 조각을 받지 못했습니다. .env 설정과 네트워크를 확인하세요.")
        return

    full_text = "".join(pieces)
    print("── 측정 결과 " + "─" * 45)
    print(f"첫 조각까지 (TTFT) : {ttft:.3f}s")
    print(f"전체 완료          : {total_seconds:.3f}s")
    print(f"조각 수            : {len(pieces)}개")
    print(f"완성된 텍스트      : {len(full_text)}자")
    print("\n── 완성된 답변 (조각을 이어 붙인 결과) " + "─" * 12)
    print(full_text)


if __name__ == "__main__":
    main()
