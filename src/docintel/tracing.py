"""Minimal span-based tracing for the query path.

Deliberately dependency-free: a ``Trace`` collects nested spans with durations
and arbitrary attributes (retrieved pages, token counts, cost). The shape mirrors
OpenTelemetry spans, so a trace can be surfaced in the API response, logged to
JSONL, or later exported to a real backend (Phoenix / OTel) without reshaping.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator


class Trace:
    def __init__(self) -> None:
        self.spans: list[dict] = []
        self._stack: list[dict] = []

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[dict]:
        node: dict = {"name": name, "attributes": dict(attributes), "children": []}
        start = time.perf_counter()
        parent = self._stack[-1] if self._stack else None
        self._stack.append(node)
        try:
            yield node
        finally:
            node["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)
            self._stack.pop()
            (parent["children"] if parent else self.spans).append(node)

    @staticmethod
    def set(node: dict, **attributes: Any) -> None:
        node["attributes"].update(attributes)

    def total_ms(self) -> float:
        return round(sum(s["duration_ms"] for s in self.spans), 2)
