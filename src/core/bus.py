"""Thread-safe typed message bus for inter-agent telemetry and decoupling."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Callable, Dict, List

from src.core.types import AgentMessage


class MessageBus:
    """Lightweight deterministic pub/sub bus with bounded audit telemetry."""

    def __init__(self, retain_history: bool = True) -> None:
        self._lock = threading.Lock()
        self._subscribers: Dict[str, List[Callable[[AgentMessage], None]]] = defaultdict(list)
        self._retain_history = retain_history
        self._history: List[AgentMessage] = []
        self._topic_counts: Dict[str, int] = defaultdict(int)

    def subscribe(self, topic: str, handler: Callable[[AgentMessage], None]) -> None:
        with self._lock:
            self._subscribers[topic].append(handler)

    def publish(self, message: AgentMessage) -> None:
        with self._lock:
            self._topic_counts[message.topic] += 1
            if self._retain_history:
                self._history.append(message)
            handlers = list(self._subscribers.get(message.topic, ()))
        for handler in handlers:
            handler(message)

    def count(self, topic: str | None = None) -> int:
        with self._lock:
            if topic is None:
                return sum(self._topic_counts.values())
            return self._topic_counts.get(topic, 0)

    def topic_breakdown(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._topic_counts)

    def recent_messages(self, limit: int = 20) -> List[AgentMessage]:
        with self._lock:
            return list(self._history[-limit:])
