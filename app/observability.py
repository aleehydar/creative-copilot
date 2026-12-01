"""Tracing hooks. Step 3 turns these into real OpenTelemetry spans (-> Phoenix).
Until then `span` is a no-op, so pipeline code is already instrumented at the right boundaries."""
from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def span(name: str, **attributes):
    yield
