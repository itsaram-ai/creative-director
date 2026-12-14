"""Log an eval run to MLflow, so prompt, model and retriever changes can be
compared run by run (`mlflow ui --backend-store-uri sqlite:///mlflow.db` to browse; a local
SQLite file by default, or set MLFLOW_TRACKING_URI).

Optional dependency: pip install mlflow-skinny
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from src.agents import PROMPT_VERSIONS
from src.llm_client import DEFAULT_MODEL


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_eval_run(report: dict, args) -> str:
    import mlflow

    # MLflow 3 refuses the old ./mlruns file store by default; use SQLite.
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(os.environ.get("CD_MLFLOW_EXPERIMENT", "creative-director-evals"))
    s = report["summary"]
    with mlflow.start_run(run_name=f"{report['mode']}-{_git_sha()}") as run:
        mlflow.log_params({
            "mode": report["mode"],
            "model": "scripted" if report["mode"] == "offline" else DEFAULT_MODEL,
            "retriever": os.environ.get("CD_RETRIEVER", "tfidf"),
            "agent_tools": os.environ.get("CD_AGENT_TOOLS", "0"),
            "repeats": args.repeats,
            "kind": args.kind or "all",
            "git_sha": _git_sha(),
            **{f"prompt_{k}": v for k, v in PROMPT_VERSIONS.items()},
        })
        metrics = {
            "checks_passed": report["passed"], "checks_total": report["total"],
            "pass_rate": s["overall"][0], "pass_rate_ci_low": s["overall"][1],
            "pass_rate_ci_high": s["overall"][2],
            "wall_time_mean_s": s["wall_time_s"]["mean"],
            "llm_calls_mean": s["llm_calls_mean"],
            "input_tokens_mean": s["tokens_mean"]["input"],
            "output_tokens_mean": s["tokens_mean"]["output"],
            "flaky_checks": len(s["flaky"]),
        }
        if s["wall_time_s"]["p95"] is not None:
            metrics["wall_time_p95_s"] = s["wall_time_s"]["p95"]
        if s["cost_usd"]["mean"] is not None:
            metrics["cost_usd_mean"] = s["cost_usd"]["mean"]
        metrics.update({f"check_{k}": v["ci"][0] for k, v in s["per_check"].items()})
        metrics.update({f"slice_{k}": v[0] for k, v in s["per_kind"].items()})
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval_report.json"
            path.write_text(json.dumps(report, indent=2))
            mlflow.log_artifact(str(path))
        return run.info.run_id
