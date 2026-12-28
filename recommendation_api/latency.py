"""외부 AI 호출을 동시에 보내고 결과를 재사용하는 공용 도구.

같은 호출은 하나로 합치고 성공한 결과는 캐시에 보관한다. 제한 시간을 넘긴 호출도
백그라운드에서 끝까지 진행되어 캐시를 채운다.
"""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from threading import Lock
from time import monotonic
from typing import Any


LOGGER = logging.getLogger("uvicorn.error")


def env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, "") or default)
    except ValueError:
        return default
    return value if value > 0 else default


class BackgroundCache:
    """같은 키의 호출을 하나로 합치고, 성공한 결과만 TTL 동안 보관한다."""

    def __init__(
        self,
        name: str,
        *,
        max_workers: int = 4,
        max_pending: int = 16,
        max_items: int = 1_000,
        ttl_seconds: float = 6 * 60 * 60,
    ) -> None:
        self.name = name
        self.max_pending = max_pending
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self._executor = ThreadPoolExecutor(max_workers, thread_name_prefix=name)
        self._lock = Lock()
        self._values: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._pending: dict[str, Future[Any]] = {}

    def submit(self, key: str, call: Callable[[], Any]) -> Future[Any]:
        """캐시된 값, 진행 중인 같은 호출, 새 호출 순서로 Future를 반환한다."""
        with self._lock:
            cached = self._values.get(key)
            if cached is not None:
                if cached[0] > monotonic():
                    self._values.move_to_end(key)
                    ready: Future[Any] = Future()
                    ready.set_result(cached[1])
                    return ready
                del self._values[key]
            future = self._pending.get(key)
            if future is None:
                if len(self._pending) >= self.max_pending:
                    raise TimeoutError(f"{self.name}: too many pending calls")
                future = self._executor.submit(self._run, key, call)
                self._pending[key] = future
            return future

    def get(self, key: str, call: Callable[[], Any], wait_seconds: float) -> Any:
        """캐시 또는 wait_seconds 안에 끝난 결과를 반환한다. 늦으면 TimeoutError."""
        future = self.submit(key, call)
        try:
            return future.result(timeout=wait_seconds)
        except FutureTimeoutError as exc:
            if future.done():  # 호출 자체가 API 타임아웃으로 실패한 경우
                raise
            raise TimeoutError(
                f"{self.name}: no result within {wait_seconds:.2f}s"
            ) from exc

    def _run(self, key: str, call: Callable[[], Any]) -> Any:
        started_at = monotonic()
        try:
            value = call()
        except Exception as exc:
            with self._lock:
                self._pending.pop(key, None)
            LOGGER.warning(
                "%s failed elapsed_ms=%d: %s",
                self.name,
                (monotonic() - started_at) * 1000,
                exc,
            )
            raise
        with self._lock:
            self._pending.pop(key, None)
            self._values[key] = (monotonic() + self.ttl_seconds, value)
            while len(self._values) > self.max_items:
                self._values.popitem(last=False)
        LOGGER.info(
            "%s completed elapsed_ms=%d",
            self.name,
            (monotonic() - started_at) * 1000,
        )
        return value


_CLIENT: Any | None = None
_CLIENT_LOCK = Lock()


def shared_openai_client() -> Any:
    """연결을 재사용하도록 프로세스에서 OpenAI 클라이언트 하나를 공유한다."""
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            try:
                import httpx
                from openai import DefaultHttpxClient, OpenAI
            except ImportError as exc:
                raise RuntimeError("openai 패키지가 설치되어 있지 않습니다") from exc
            client = OpenAI(
                timeout=env_float("OPENAI_TIMEOUT_SECONDS", 20.0),
                max_retries=1,
                # 기본값은 5초만 쉬어도 연결을 끊어, 요청이 뜸하면 매번 새로 연결한다.
                http_client=DefaultHttpxClient(
                    limits=httpx.Limits(
                        max_connections=100,
                        max_keepalive_connections=40,
                        keepalive_expiry=env_float("OPENAI_KEEPALIVE_SECONDS", 120.0),
                    )
                ),
            )
            # 하위 모듈은 처음 접근할 때 로드된다. 여러 스레드가 동시에 처음
            # 접근하면 import 교착이 날 수 있어 락 안에서 미리 로드한다.
            _ = client.responses, client.embeddings
            _CLIENT = client
        return _CLIENT
