"""Single-shot vs best-of-n on the golden set, rewarded by the verifiers.

  python -m rl.compare --offline                 # seeded noisy stand-in model
  python -m rl.compare --n 1 2 4 --limit 10      # real model (subscription or key)
  python -m rl.compare --offline --dump rollouts.jsonl

For each brief and seed, draw max(n) samples once and score best-of-k on
the first k of them, so every n is compared on the same draws. Reports mean
reward and solve rate (every check passed) with 95% bootstrap CIs over
briefs, plus pass@n: the unbiased estimate (Chen et al., 2021) of the chance
that at least one of n samples solves the brief, computed from all the
samples drawn. Best-of-n with the verifier as selector should match it,
because the verifier is exact; with a noisy selector (an LLM judge) it
would fall below. pass@n flattening out as n grows means a brief's samples
fail the same way, which caps what more sampling can buy.

--dump writes every scored sample as JSONL (brief, action, reward, checks),
the raw material for rejection-sampling fine-tuning: keep the solved ones.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.stats import bootstrap_ci, mean  # noqa: E402
from rl.env import CreativeEnv  # noqa: E402
from rl.noisy import NoisyScriptedClient  # noqa: E402
from rl.policies import ModelPolicy, best_of, sample_actions  # noqa: E402


def run(ns: list[int], seeds: int, offline: bool, fault_rate: float,
        kinds=None, limit: int | None = None, dump: Path | None = None) -> dict:
    ns = sorted(set(ns))
    env = CreativeEnv(kinds=kinds)
    if limit:
        env.cases = env.cases[:limit]
    per_brief = {n: {"reward": {}, "solved": {}} for n in ns}
    all_solved: dict[str, list[int]] = {}
    dump_fh = dump.open("w", encoding="utf-8") if dump else None
    try:
        for seed in range(seeds):
            client = NoisyScriptedClient(seed, fault_rate) if offline else None
            policy = ModelPolicy(client)
            for case in env.cases:
                obs, _ = env.reset(options={"case_id": case["id"]})
                samples = sample_actions(policy, env, max(ns))
                for n in ns:
                    best = best_of(samples, n)
                    per_brief[n]["reward"].setdefault(obs.case_id, []).append(best.reward)
                    per_brief[n]["solved"].setdefault(obs.case_id, []).append(
                        float(best.info["solved"]))
                all_solved.setdefault(obs.case_id, []).extend(
                    int(x.info["solved"]) for x in samples)
                if dump_fh:
                    for i, s in enumerate(samples):
                        dump_fh.write(json.dumps({
                            "case_id": obs.case_id, "seed": seed, "sample": i,
                            "brief": obs.brief.model_dump(),
                            "evidence_ids": obs.retrieved_ids,
                            "action": _jsonable(s.action), "reward": s.reward,
                            "solved": s.info["solved"], "checks": s.info["checks"],
                        }) + "\n")
                print(f"seed {seed} {obs.case_id}: "
                      + " ".join(f"{s.reward:.2f}" for s in samples), file=sys.stderr)
    finally:
        if dump_fh:
            dump_fh.close()
        env.close()

    results = {}
    for n in ns:
        rewards = [mean(v) for v in per_brief[n]["reward"].values()]
        solved = [mean(v) for v in per_brief[n]["solved"].values()]
        row = {"mean_reward": bootstrap_ci(rewards), "solve_rate": bootstrap_ci(solved)}
        row["pass_at_n"] = mean([pass_at_k(len(v), sum(v), n) for v in all_solved.values()])
        results[str(n)] = row
    return {"mode": "offline" if offline else "live", "seeds": seeds, "briefs": len(env.cases),
            "fault_rate": fault_rate if offline else None, "results": results}


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    prob_all_fail = 1.0
    for i in range(n - c + 1, n + 1):
        prob_all_fail *= 1 - k / i
    return 1 - prob_all_fail


def _jsonable(action: dict) -> dict:
    return {k: (v.model_dump() if hasattr(v, "model_dump") else v) for k, v in action.items()}


def markdown(report: dict) -> str:
    def ci(t):
        return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"

    head = (f"### Best-of-n vs single-shot ({report['mode']}, {report['briefs']} briefs "
            f"x {report['seeds']} seeds"
            + (f", synthetic fault rate {report['fault_rate']}" if report["fault_rate"] else "")
            + ")")
    lines = [head, "", "| n | Mean reward [95% CI] | Solve rate [95% CI] | pass@n |",
             "| --- | --- | --- | --- |"]
    for n, r in report["results"].items():
        lines.append(f"| {n} | {ci(r['mean_reward'])} | {ci(r['solve_rate'])} | "
                     f"{r['pass_at_n']:.2f} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--seeds", type=int, default=None, help="default: 20 offline, 1 live")
    p.add_argument("--offline", action="store_true", help="seeded noisy stand-in model")
    p.add_argument("--fault-rate", type=float, default=0.3)
    p.add_argument("--kind", choices=["standard", "hard", "injection"], nargs="+", default=None)
    p.add_argument("--limit", type=int, default=None, help="first N briefs only")
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--dump", type=Path, default=None, help="write scored samples as JSONL")
    a = p.parse_args(argv)
    seeds = a.seeds or (20 if a.offline else 1)
    report = run(a.n, seeds, a.offline, a.fault_rate,
                 kinds=tuple(a.kind) if a.kind else None, limit=a.limit, dump=a.dump)
    table = markdown(report)
    print(table)
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(table + "\n")
    if a.report:
        a.report.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
