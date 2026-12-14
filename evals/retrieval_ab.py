"""A/B the retrievers on the labelled query set.

    python -m evals.retrieval_ab                 # every retriever that can load
    python -m evals.retrieval_ab --only tfidf bm25

Metrics, per retriever, overall and split by query kind:
- recall@k : share of a query's relevant chunks found in the top k
- hit@1    : top result is relevant
- MRR      : mean of 1 / rank of the first relevant chunk (0 if none in top 10)

Prints a Markdown table, and appends it to $GITHUB_STEP_SUMMARY in CI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval import load_chunks  # noqa: E402
from src.retrievers import RETRIEVERS, make_retriever  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
QUERIES = ROOT / "evals" / "retrieval_queries.json"


def score(retriever, queries: list[dict], k: int) -> dict[str, float]:
    recall = hit1 = mrr = 0.0
    for item in queries:
        relevant = set(item["relevant"])
        ranked = [c.id for c, _ in retriever.search(item["q"], k=10)]
        recall += len(relevant & set(ranked[:k])) / len(relevant)
        hit1 += bool(ranked) and ranked[0] in relevant
        first = next((i for i, cid in enumerate(ranked, 1) if cid in relevant), None)
        mrr += 1 / first if first else 0.0
    n = len(queries)
    return {f"recall@{k}": recall / n, "hit@1": hit1 / n, "mrr": mrr / n}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=list(RETRIEVERS))
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--json", type=Path, default=None, help="write results here")
    args = parser.parse_args(argv)

    chunks = load_chunks(ROOT / "knowledge")
    queries = json.loads(QUERIES.read_text())["queries"]
    groups = {"all": queries,
              "lexical": [q for q in queries if q["kind"] == "lexical"],
              "paraphrase": [q for q in queries if q["kind"] == "paraphrase"]}

    results: dict[str, dict] = {}
    for name in args.only:
        try:
            retriever = make_retriever(name, chunks)
        except ImportError as err:
            print(f"skipping {name}: {err}", file=sys.stderr)
            continue
        results[name] = {g: score(retriever, qs, args.k) for g, qs in groups.items()}

    k = f"recall@{args.k}"
    lines = [f"Retrieval A/B: {len(chunks)} chunks, {len(queries)} labelled queries "
             f"({len(groups['lexical'])} lexical, {len(groups['paraphrase'])} paraphrase)",
             "",
             f"| Retriever | {k} | hit@1 | MRR | {k} lexical | {k} paraphrase |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['all'][k]:.2f} | {r['all']['hit@1']:.2f} | "
                     f"{r['all']['mrr']:.2f} | {r['lexical'][k]:.2f} | "
                     f"{r['paraphrase'][k]:.2f} |")
    table = "\n".join(lines)
    print(table)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(table + "\n")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
