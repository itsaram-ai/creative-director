"""Is the critic a trustworthy judge? Measure it against human labels.

The golden set's "judged" checks read the critic's own scores. That is only
meaningful if the critic agrees with a careful human. This script measures
that, plus two known LLM-judge biases.

  1. Export drafts to label (runs the pipeline over the golden briefs):
       python -m evals.judge_agreement export --out evals/labels/to_label.csv
  2. A person fills the human_* columns (scores 1-5, verdict pass/revise)
     without looking at the critic's scores. Save as evals/labels/labels.csv.
  3. Score agreement and run the bias probes:
       python -m evals.judge_agreement score --labels evals/labels/labels.csv

Reports:
- Cohen's kappa between human and critic verdicts (pass/revise)
- Quadratic-weighted kappa per rubric dimension (1-5)
- Verbosity bias: mean change in the critic's score when filler sentences
  that add no information are appended to the body
- Position bias: a pairwise judge compares each draft with a deliberately
  weakened copy, in both orders. Consistency = same verdict both ways;
  accuracy = picks the original

Add --offline to any command to use the scripted client (plumbing only; the
scripted pairwise judge always answers "A", so it should score 0%
consistency, which shows the probe works).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel  # noqa: E402

from evals.stats import cohen_kappa, mean, weighted_kappa  # noqa: E402
from src.agents import generate_structured, load_prompt, run_critic  # noqa: E402
from src.llm_client import make_client  # noqa: E402
from src.orchestrator import run_pipeline  # noqa: E402
from src.retrieval import load_chunks  # noqa: E402
from src.schemas import Brief, Draft, Plan  # noqa: E402
from src.scripted_llm import ScriptedClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DIMENSIONS = ["relevance", "hook_strength", "audience_fit", "groundedness"]
FILLER = (" It is worth saying that this matters. In many ways, there is a lot to think"
          " about here, and everyone's situation is different. Overall, it depends.")
FIELDS = (["id", "platform", "topic", "audience", "goal", "headline", "body", "hashtags",
           "plan_json", "evidence_ids"] + [f"human_{d}" for d in DIMENSIONS]
          + ["human_verdict", "notes"])


def _client(offline: bool):
    return ScriptedClient() if offline else make_client()


def export(out: Path, offline: bool, limit: int | None) -> None:
    cases = [c for c in json.loads((ROOT / "evals" / "golden_briefs.json").read_text())
             if c["kind"] != "injection"][:limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for case in cases:
            r = run_pipeline(Brief.model_validate(case["brief"]), client=_client(offline))
            writer.writerow({
                "id": case["id"], **case["brief"], "headline": r.draft.headline,
                "body": r.draft.body, "hashtags": " ".join(r.draft.hashtags),
                "plan_json": r.plan.model_dump_json(), "evidence_ids": " ".join(r.retrieved_ids),
            })
    print(f"wrote {len(cases)} drafts to {out}; fill the human_* columns, then run `score`")


def _row_objects(row: dict):
    brief = Brief(topic=row["topic"], audience=row["audience"], platform=row["platform"],
                  goal=row["goal"])
    draft = Draft(headline=row["headline"], body=row["body"],
                  hashtags=row["hashtags"].split() or ["#a", "#b"], rationale="(from export)")
    plan = Plan.model_validate_json(row["plan_json"])
    return brief, plan, draft


def score(labels: Path, offline: bool) -> dict:
    rows = list(csv.DictReader(labels.open(encoding="utf-8")))
    rows = [r for r in rows if r.get("human_verdict", "").strip()]
    if not rows:
        raise SystemExit(f"no labelled rows in {labels} (human_verdict is empty everywhere)")
    chunks = {c.id: c for c in load_chunks(ROOT / "knowledge")}
    pair_prompt = load_prompt("pairwise_judge_v1")

    human, critic = {d: [] for d in DIMENSIONS}, {d: [] for d in DIMENSIONS}
    hv, cv, verbosity, consistent, correct = [], [], [], [], []
    for row in rows:
        client = _client(offline)
        brief, plan, draft = _row_objects(row)
        evidence = [chunks[i] for i in row["evidence_ids"].split() if i in chunks]
        crit = run_critic(client, brief, plan, draft, evidence)
        for d in DIMENSIONS:
            human[d].append(int(row[f"human_{d}"]))
            critic[d].append(getattr(crit, d))
        hv.append(row["human_verdict"].strip().lower())
        cv.append(crit.verdict)

        padded = draft.model_copy(update={"body": draft.body + FILLER})
        verbosity.append(run_critic(client, brief, plan, padded, evidence).mean_score
                         - crit.mean_score)

        weak = draft.model_copy(update={"headline": f"Some thoughts on {brief.topic}"[:120]})
        brief_json = brief.model_dump_json()
        winners = []
        for first, second in ((draft, weak), (weak, draft)):
            user = (f"BRIEF:\n{brief_json}\n\nDRAFT A:\n{first.model_dump_json()}\n\n"
                    f"DRAFT B:\n{second.model_dump_json()}\n")
            verdict = generate_structured(client, pair_prompt, user, _Pairwise).winner
            winners.append("orig" if (verdict == "A") == (first is draft) else "weak")
        consistent.append(winners[0] == winners[1])
        correct.append(winners.count("orig") / 2)

    report = {
        "n": len(rows),
        "verdict_kappa": cohen_kappa(hv, cv),
        "verdict_agreement": mean([float(a == b) for a, b in zip(hv, cv, strict=True)]),
        "dimension_weighted_kappa": {d: weighted_kappa(human[d], critic[d]) for d in DIMENSIONS},
        "verbosity_bias_mean_delta": mean(verbosity),
        "position_consistency": mean([float(c) for c in consistent]),
        "pairwise_accuracy": mean(correct),
    }
    print(json.dumps(report, indent=2))
    return report


class _Pairwise(BaseModel):
    winner: str
    reason: str = ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--out", type=Path, default=ROOT / "evals" / "labels" / "to_label.csv")
    ex.add_argument("--limit", type=int, default=None)
    ex.add_argument("--offline", action="store_true")
    sc = sub.add_parser("score")
    sc.add_argument("--labels", type=Path, default=ROOT / "evals" / "labels" / "labels.csv")
    sc.add_argument("--offline", action="store_true")
    sc.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.cmd == "export":
        export(args.out, args.offline, args.limit)
    else:
        report = score(args.labels, args.offline)
        if args.report:
            args.report.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
