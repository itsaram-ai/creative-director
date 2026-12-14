"""Structured logs and Prometheus metrics.

Logs: one JSON object per line on stderr, every line tagged with the
request id of the HTTP request that caused it (or "-" outside a request),
so a run can be followed from request to LLM calls to result.
Level from CD_LOG_LEVEL (default INFO).

Metrics: exposed at GET /metrics in Prometheus text format.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import sys
import time

from prometheus_client import Counter, Histogram

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

RUNS = Counter("cd_runs_total", "Pipeline runs finished", ["status"])
RUN_SECONDS = Histogram("cd_run_seconds", "Wall time of a pipeline run",
                        buckets=(1, 2, 5, 10, 20, 30, 60, 120, 300))
LLM_CALLS = Counter("cd_llm_calls_total", "LLM calls made by pipeline runs")
TOKENS = Counter("cd_tokens_total", "Tokens used by pipeline runs", ["direction"])
COST = Counter("cd_cost_usd_total", "Estimated spend of pipeline runs in USD")
REVISIONS = Histogram("cd_revisions", "Critic-driven revisions per run", buckets=(0, 1, 2))
HTTP_SECONDS = Histogram("cd_http_request_seconds", "HTTP request latency",
                         ["method", "route", "status"])


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "msg": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


class RequestIdFilter(logging.Filter):
    """Stamp the request id onto the record when it is created, not when it
    is formatted (a handler may format later, outside the request)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging() -> None:
    root = logging.getLogger()
    if any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())
    root.handlers = [handler]
    root.setLevel(os.environ.get("CD_LOG_LEVEL", "INFO").upper())


def log(logger: logging.Logger, msg: str, level: int = logging.INFO, **fields) -> None:
    logger.log(level, msg, extra={"fields": fields, "request_id": request_id_var.get()})


def record_run(status: str, result=None, started: float | None = None) -> None:
    RUNS.labels(status=status).inc()
    if started is not None:
        RUN_SECONDS.observe(time.perf_counter() - started)
    if result is not None:
        u = result.usage
        LLM_CALLS.inc(u.llm_calls)
        TOKENS.labels(direction="input").inc(u.input_tokens)
        TOKENS.labels(direction="output").inc(u.output_tokens)
        if u.cost_usd:
            COST.inc(u.cost_usd)
        REVISIONS.observe(result.revisions)
