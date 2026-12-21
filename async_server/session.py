"""客户端 session、episode 绑定和请求幂等缓存。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from threading import RLock
from typing import Any
import uuid

from async_server.protocol import Request, Response


class SessionError(RuntimeError):
    """session 状态不允许当前操作时抛出。"""


class DuplicateRequestError(SessionError):
    """同一 request_id 被用于不同请求时抛出。"""


@dataclass(slots=True)
class ClientSession:
    NON_CACHEABLE_OPS = frozenset({"read_snapshot", "policy_snapshot", "get_latest", "poll"})

    session_id: str
    cache_size: int = 256
    episode_id: str | None = None
    owns_episode: bool = False
    subscriptions: set[str] = field(default_factory=set)
    closed: bool = False
    _responses: OrderedDict[str, tuple[dict[str, Any], Response]] = field(
        default_factory=OrderedDict,
        init=False,
        repr=False,
    )

    def bind_episode(self, episode_id: str, *, owner: bool = True) -> None:
        self._ensure_open()
        self.episode_id = episode_id
        self.owns_episode = owner
        self.subscriptions.clear()

    def subscribe(self, streams: tuple[str, ...]) -> tuple[str, ...]:
        self.require_episode()
        self.subscriptions.update(streams)
        return tuple(sorted(self.subscriptions))

    def require_episode(self) -> str:
        self._ensure_open()
        if self.episode_id is None:
            raise SessionError("reset must bind the session to an episode first")
        return self.episode_id

    def require_subscription(self, stream: str) -> None:
        self.require_episode()
        if stream not in self.subscriptions:
            raise SessionError(f"stream {stream!r} is not subscribed")

    def cached_response(self, request: Request) -> Response | None:
        cached = self._responses.get(request.request_id)
        if cached is None:
            return None
        original, response = cached
        if original != request.to_dict():
            raise DuplicateRequestError(f"request_id {request.request_id!r} was reused with different content")
        self._responses.move_to_end(request.request_id)
        return response

    def remember(self, request: Request, response: Response) -> None:
        if request.op in self.NON_CACHEABLE_OPS:
            return
        self._responses[request.request_id] = (request.to_dict(), response)
        self._responses.move_to_end(request.request_id)
        while len(self._responses) > self.cache_size:
            self._responses.popitem(last=False)

    def close(self) -> None:
        self.closed = True

    def _ensure_open(self) -> None:
        if self.closed:
            raise SessionError("session is closed")


class SessionManager:
    """为并发网络连接维护彼此隔离的 session。"""

    def __init__(self, cache_size: int = 256):
        if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size <= 0:
            raise ValueError("cache_size must be a positive integer")
        self.cache_size = cache_size
        self._sessions: dict[str, ClientSession] = {}
        self._lock = RLock()

    def create(self) -> ClientSession:
        with self._lock:
            session = ClientSession(uuid.uuid4().hex, cache_size=self.cache_size)
            self._sessions[session.session_id] = session
            return session

    def get(self, session_id: str) -> ClientSession:
        with self._lock:
            try:
                return self._sessions[session_id]
            except KeyError as exc:
                raise SessionError(f"unknown session {session_id!r}") from exc

    def remove(self, session_id: str) -> ClientSession | None:
        with self._lock:
            return self._sessions.pop(session_id, None)

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)
