"""Optional OpenTelemetry tracing. Strictly no-op unless an exporter is configured.

build_tracer() returns None when nothing is configured (the pipeline then runs exactly as before).
OpenTelemetry is imported lazily inside build_tracer, so importing this module costs nothing.

Exporters (OTLP/HTTP):
  * OTEL_EXPORTER_OTLP_ENDPOINT        - any OTLP collector, e.g. a local Arize Phoenix at http://localhost:6006
  * LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST - Langfuse's OTLP endpoint
Question and answer text are never put in span attributes unless TRACE_CONTENT=1.
"""

from __future__ import annotations

import base64
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

SERVICE_NAME = "rag-eval-demo"


def trace_content_enabled() -> bool:
    return os.environ.get("TRACE_CONTENT", "0") == "1"


class SpanHandle:
    """Thin wrapper so callers never touch the OpenTelemetry API directly."""

    def __init__(self, span: Any) -> None:
        self._span = span

    def set(self, **attrs: Any) -> None:
        for key, value in attrs.items():
            if value is not None:
                self._span.set_attribute(key.replace("__", "."), value)


class Tracer:
    def __init__(self, provider: Any) -> None:
        self._provider = provider
        self._tracer = provider.get_tracer(SERVICE_NAME)

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[SpanHandle]:
        with self._tracer.start_as_current_span(name) as sp:
            handle = SpanHandle(sp)
            handle.set(**attrs)
            yield handle

    def flush(self) -> None:
        self._provider.force_flush()


def _langfuse_headers(public: str, secret: str) -> dict[str, str]:
    token = base64.b64encode(f"{public}:{secret}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def build_tracer(span_exporter: Any = None) -> Tracer | None:
    """Return a Tracer, or None when no exporter is configured (and none injected)."""
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    lf_public = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    lf_secret = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    lf_host = os.environ.get("LANGFUSE_HOST", "").strip().rstrip("/")
    use_langfuse = bool(lf_public and lf_secret and lf_host)
    if span_exporter is None and not endpoint and not use_langfuse:
        return None

    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    if span_exporter is not None:
        # Injected exporter (tests): export synchronously so spans are visible immediately.
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        if endpoint:
            # Standard OTLP/HTTP; the exporter appends /v1/traces to the base endpoint itself.
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        if use_langfuse:
            provider.add_span_processor(
                BatchSpanProcessor(
                    OTLPSpanExporter(
                        endpoint=f"{lf_host}/api/public/otel/v1/traces",
                        headers=_langfuse_headers(lf_public, lf_secret),
                    )
                )
            )
    return Tracer(provider)
