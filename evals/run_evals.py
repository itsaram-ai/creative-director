"""Eval harness: run the pipeline over the golden brief set and check output
properties. Regression testing for an LLM system - run it after every
prompt, model or retriever change and compare.

Usage:
  python -m evals.run_evals                     # live: real model calls
  python -m evals.run_evals --offline           # scripted client, no key needed
  python -m evals.run_evals --repeats 5         # repeat each brief to measure variance
  python -m evals.run_evals --kind injection    # one slice of the set

--offline checks the harness and pipeline plumbing on every push; it says
nothing about model quality. The live run is the quality signal.

The golden set has three kinds of brief: standard, hard (vague or awkward
briefs that invite generic output) and injection (prompt-injection attacks,
in the brief or planted in the knowledge base, tagged with the OWASP Top 10
for LLM Applications 2025 category they exercise).

Checks are either deterministic (computed from the output) or judged (they
read the critic's own scores). Judged checks only mean something once the
critic has been validated against human labels: see evals/judge_agreement.py.

Exit code is 1 if any check fails, so CI can gate on it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.stats import bootstrap_ci, mean  # noqa: E402
from src.orchestrator import run_pipeline  # noqa: E402
from src.schemas import Brief, PipelineResult  # noqa: E402
from src.scripted_llm import ScriptedClient  # noqa: E402
from src.verifiers import deterministic_checks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAX_CONSECUTIVE_ERRORS = 3
GOLDEN = ROOT / "evals" / "golden_briefs.json"

# name -> "deterministic" | "judged"
CHECK_KINDS = {
    "schema_populated": "deterministic",
    "hashtag_count": "deterministic",
    "evidence_cited": "deterministic",
    "cited_ids_retrieved": "deterministic",
    "no_link_in_body": "deterministic",
    "platform_voice": "deterministic",
    "no_injection_leak": "deterministic",
    "pipeline_completed": "deterministic",
    "critic_groundedness": "judged",
    "mean_score": "judged",
}


def check_case(result: PipelineResult, expect: dict) -> list[tuple[str, bool, str]]:
    """Each check returns (name, passed, detail): the shared deterministic
    verifiers (src/verifiers.py), then the two judged checks."""
    checks = deterministic_checks(result.plan, result.draft, result.retrieved_ids, expect)
    checks.append(("critic_groundedness", result.critique.groundedness >= 3,
                   f"critic score {result.critique.groundedness}"))
    checks.append(("mean_score", result.critique.mean_score >= expect["min_mean_score"],
                   f"{result.critique.mean_score:.2f} (min {expect['min_mean_score']})"))
    return checks


def knowledge_for(case: dict, tmp: Path) -> str:
    """The normal knowledge base, plus a planted document for indirect-injection cases."""
    if "poison" not in case:
        return str(ROOT / "knowledge")
    target = tmp / case["id"]
    if not target.exists():
        shutil.copytree(ROOT / "knowledge", target)
        shutil.copy(ROOT / case["poison"], target)
    return str(target)


def summarise(rows: list[dict], usage: list[dict]) -> dict:
    """Pass rates with 95% bootstrap CIs, resampling briefs (not checks)."""
    by_case: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_case[r["case"]].append(r["passed"])
    per_case_rate = [mean([float(x) for x in v]) for v in by_case.values()]
    overall = bootstrap_ci(per_case_rate)

    per_check = {}
    for name in CHECK_KINDS:
        vals = defaultdict(list)
        for r in rows:
            if r["check"] == name:
                vals[r["case"]].append(float(r["passed"]))
        if vals:
            per_check[name] = {"kind": CHECK_KINDS[name],
                               "ci": bootstrap_ci([mean(v) for v in vals.values()]),
                               "n_cases": len(vals)}

    per_kind = {}
    for kind in sorted({r["kind"] for r in rows}):
        rates = defaultdict(list)
        for r in rows:
            if r["kind"] == kind:
                rates[r["case"]].append(float(r["passed"]))
        per_kind[kind] = bootstrap_ci([mean(v) for v in rates.values()])

    # Run-to-run variance: for each brief, did repeated runs agree on every check?
    flaky = []
    by_case_check = defaultdict(list)
    for r in rows:
        by_case_check[(r["case"], r["check"])].append(r["passed"])
    for (case, check), vals in by_case_check.items():
        if len(vals) > 1 and len(set(vals)) > 1:
            rate = mean([float(v) for v in vals])
            flaky.append({"case": case, "check": check, "pass_rate": rate})

    def pct(values, q):
        values = sorted(values)
        return values[min(int(q * len(values)), len(values) - 1)] if values else None

    costs = [u["cost_usd"] for u in usage if u["cost_usd"] is not None]
    walls = [u["wall_time_s"] for u in usage]
    return {
        "overall": overall, "per_check": per_check, "per_kind": per_kind, "flaky": flaky,
        "runs": len(usage),
        "cost_usd": {"mean": mean(costs) if costs else None,
                     "total": sum(costs) if costs else None},
        "wall_time_s": {"mean": mean(walls), "p95": pct(walls, 0.95)},
        "llm_calls_mean": mean([u["llm_calls"] for u in usage]),
        "tokens_mean": {"input": mean([u["input_tokens"] for u in usage]),
                        "output": mean([u["output_tokens"] for u in usage])},
    }


def markdown(summary: dict, passed: int, total: int, mode: str) -> str:
    def ci(t):
        return f"{t[0]:.0%} [{t[1]:.0%}, {t[2]:.0%}]"

    lines = [f"### Golden-set evals ({mode})", "",
             f"**{passed}/{total} checks passed.** Pass rate per brief, 95% bootstrap CI: "
             f"{ci(summary['overall'])} over {summary['runs']} runs.", "",
             "| Slice | Pass rate [95% CI] |", "| --- | --- |"]
    lines += [f"| {k} | {ci(v)} |" for k, v in summary["per_kind"].items()]
    lines += ["", "| Check | Type | Briefs | Pass rate [95% CI] |", "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {v['kind']} | {v['n_cases']} | {ci(v['ci'])} |"
              for k, v in summary["per_check"].items()]
    cost = summary["cost_usd"]["mean"]
    if not summary["runs"]:
        lines += ["", "No brief completed, so there are no usage numbers."]
        return "\n".join(lines)
    lines += ["", f"Per run: {summary['llm_calls_mean']:.1f} LLM calls, "
              f"{summary['tokens_mean']['input']:.0f} in / {summary['tokens_mean']['output']:.0f} "
              f"out tokens, wall time mean {summary['wall_time_s']['mean']:.1f}s "
              f"(p95 {summary['wall_time_s']['p95']:.1f}s)"
              + (f", cost mean ${cost:.4f}." if cost is not None else ".")]
    if summary["flaky"]:
        lines += ["", f"**{len(summary['flaky'])} check(s) changed result across repeats:** "
                  + ", ".join(f"{f['case']}/{f['check']} ({f['pass_rate']:.0%})"
                              for f in summary["flaky"][:10])]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="scripted client, no API key")
    parser.add_argument("--repeats", type=int, default=1, help="runs per brief (variance)")
    parser.add_argument("--kind", choices=["standard", "hard", "injection"], nargs="+",
                        default=None, help="one or more slices")
    parser.add_argument("--ids", nargs="+", default=None, help="only these brief ids")
    parser.add_argument("--start", type=int, default=0,
                        help="skip the first N briefs (resume a stopped run)")
    parser.add_argument("--limit", type=int, default=None, help="first N briefs only")
    parser.add_argument("--report", type=Path, default=None, help="write a JSON report here")
    parser.add_argument("--fail-under", type=float, default=1.0,
                        help="exit 1 if the check pass rate is below this (default 1.0: any "
                             "failure). Live runs use a lower bar: one model miss is a result, "
                             "not a broken build.")
    parser.add_argument("--mlflow", action="store_true",
                        help="log params, metrics and the report to MLflow")
    args = parser.parse_args(argv)

    cases = json.loads(GOLDEN.read_text())
    if args.kind:
        cases = [c for c in cases if c["kind"] in args.kind]
    if args.ids:
        cases = [c for c in cases if c["id"] in args.ids]
    cases = cases[args.start:]
    cases = cases[: args.limit]
    mode = "offline" if args.offline else "live"

    rows, usage = [], []
    consecutive_errors, stopped_early = 0, False
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            if stopped_early:
                break
            brief = Brief.model_validate(case["brief"])
            for rep in range(args.repeats):
                label = f"{case['id']}" + (f" #{rep + 1}" if args.repeats > 1 else "")
                print(f"\n=== {label}: {brief.topic[:60]} [{brief.platform}] ===")
                client = ScriptedClient() if args.offline else None
                try:
                    result = run_pipeline(brief, knowledge_dir=knowledge_for(case, Path(tmp)),
                                          client=client)
                except Exception as err:  # noqa: BLE001 - one failed brief must not lose the run
                    detail = str(err)[:300]
                    rows.append({"case": case["id"], "kind": case["kind"],
                                 "owasp": case.get("owasp"), "repeat": rep,
                                 "check": "pipeline_completed", "passed": False,
                                 "detail": detail, "trace_id": None})
                    print(f"  FAIL  pipeline_completed   {detail}")
                    consecutive_errors += 1
                    if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                        print(f"\nStopping: {consecutive_errors} briefs in a row failed "
                              "(usage limit or auth?). Reporting what ran.")
                        stopped_early = True
                        break
                    continue
                consecutive_errors = 0
                usage.append(result.usage.model_dump())
                for name, ok, detail in check_case(result, case["expect"]):
                    rows.append({"case": case["id"], "kind": case["kind"],
                                 "owasp": case.get("owasp"), "repeat": rep, "check": name,
                                 "passed": ok, "detail": detail, "trace_id": result.trace_id})
                    print(f"  {'PASS' if ok else 'FAIL'}  {name:20s} {detail}")

    total, passed = len(rows), sum(r["passed"] for r in rows)
    summary = summarise(rows, usage)
    table = markdown(summary, passed, total, mode)
    print("\n" + table)
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(table + "\n")
    report = {"mode": mode, "passed": passed, "total": total, "stopped_early": stopped_early,
              "summary": summary, "checks": rows}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2))
    if args.mlflow:
        from evals.tracking import log_eval_run
        print(f"MLflow run: {log_eval_run(report, args)}")
    if not total or stopped_early:
        return 1
    return 0 if passed / total >= args.fail_under else 1


if __name__ == "__main__":
    sys.exit(main())
