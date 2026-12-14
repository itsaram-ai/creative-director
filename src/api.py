"""HTTP service around the pipeline.

    uvicorn src.api:app --reload

POST /runs starts a run in the background and returns its id at once (a
full run makes 3-7 LLM calls, too slow to hold a request open). Poll
GET /runs/{id} for the result and GET /runs/{id}/trace for the decision
trace. Runs are kept in memory: this is a single-process demo service,
not a job queue.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from . import __version__
from .observability import (
    HTTP_SECONDS,
    configure_logging,
    log,
    record_run,
    request_id_var,
)
from .orchestrator import run_pipeline
from .schemas import Brief, PipelineResult
from .tracing import TRACES_DIR

KNOWLEDGE_DIR = os.environ.get(
    "CD_KNOWLEDGE_DIR",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "knowledge"))

configure_logging()
logger = logging.getLogger("creative_director.api")
app = FastAPI(title="creative-director", version=__version__)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Tag every log line with a request id; time every request."""
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    token = request_id_var.set(rid)
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = rid
        return response
    finally:
        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        HTTP_SECONDS.labels(request.method, getattr(route, "path", "unmatched"),
                            str(status)).observe(elapsed)
        log(logger, "http_request", method=request.method, path=request.url.path,
            status=status, latency_ms=round(elapsed * 1000, 1))
        request_id_var.reset(token)


class RunStatus(BaseModel):
    run_id: str
    status: Literal["queued", "running", "done", "failed"]
    created_at: float
    finished_at: float | None = None
    error: str | None = None
    result: PipelineResult | None = None


_runs: dict[str, RunStatus] = {}
_lock = threading.Lock()


def _execute(run_id: str, brief: Brief, request_id: str) -> None:
    token = request_id_var.set(request_id)
    with _lock:
        _runs[run_id].status = "running"
    started = time.perf_counter()
    log(logger, "run_started", run_id=run_id, platform=brief.platform)
    try:
        result = run_pipeline(brief, knowledge_dir=KNOWLEDGE_DIR)
        update = {"status": "done", "result": result}
        record_run("done", result, started)
        log(logger, "run_done", run_id=run_id, trace_id=result.trace_id,
            revisions=result.revisions, verdict=result.critique.verdict,
            **result.usage.model_dump())
    except Exception as err:  # noqa: BLE001 - surfaced to the caller
        update = {"status": "failed", "error": f"{type(err).__name__}: {err}"}
        record_run("failed", started=started)
        logger.exception("run_failed", extra={"fields": {"run_id": run_id},
                                              "request_id": request_id})
    finally:
        request_id_var.reset(token)
    with _lock:
        run = _runs[run_id]
        for key, value in update.items():
            setattr(run, key, value)
        run.finished_at = time.time()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__,
            "backend": os.environ.get("CD_BACKEND", "auto")}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/runs", response_model=RunStatus, status_code=202)
def create_run(brief: Brief, background: BackgroundTasks) -> RunStatus:
    run = RunStatus(run_id=uuid.uuid4().hex[:12], status="queued",
                    created_at=time.time())
    with _lock:
        _runs[run.run_id] = run
    background.add_task(_execute, run.run_id, brief, request_id_var.get())
    return run


@app.get("/runs/{run_id}", response_model=RunStatus)
def get_run(run_id: str) -> RunStatus:
    run = _runs.get(run_id)
    if run is None:
        raise HTTPException(404, "unknown run_id")
    return run


@app.get("/runs/{run_id}/trace")
def get_trace(run_id: str) -> list[dict]:
    run = _runs.get(run_id)
    if run is None:
        raise HTTPException(404, "unknown run_id")
    if run.result is None:
        raise HTTPException(409, f"run is {run.status}; no trace yet")
    path = TRACES_DIR / f"{run.result.trace_id}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]
