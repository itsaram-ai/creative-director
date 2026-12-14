"""A Gymnasium-style environment whose reward is the deterministic verifiers.

One episode = one golden brief (a contextual bandit: a single step).

- reset() picks a brief, retrieves evidence for it (planting the poisoned
  document for indirect-injection briefs) and returns the observation:
  the brief, the evidence chunks and the platform rules.
- step(action) takes an action = a content plan plus a draft, runs the
  shared verifiers (src/verifiers.py, the same ones the eval harness uses)
  and returns reward = fraction of applicable checks passed. info carries
  the per-check breakdown and `solved` (every check passed).

Only programmatic checks feed the reward. The critic's scores are left out
on purpose: an unvalidated LLM judge as reward is an invitation to reward
hacking. The API follows Gymnasium (reset -> (obs, info); step -> (obs,
reward, terminated, truncated, info)) without depending on it.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from src.orchestrator import retrieve
from src.schemas import Brief, Draft, Plan
from src.tools import PLATFORM_RULES
from src.verifiers import deterministic_checks

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "evals" / "golden_briefs.json"


@dataclass
class Observation:
    case_id: str
    kind: str
    brief: Brief
    evidence: list[dict]          # [{"id", "source", "text"}]
    platform_rules: dict
    chunks: list = field(repr=False, default_factory=list)  # for policies that reuse agents.py

    @property
    def retrieved_ids(self) -> list[str]:
        return [e["id"] for e in self.evidence]


class CreativeEnv:
    """Iterate over (or sample) golden briefs; reward drafts with the verifiers."""

    def __init__(self, cases: list[dict] | None = None, kinds: tuple[str, ...] | None = None,
                 retriever: str | None = None, reward: str = "fraction"):
        if reward not in ("fraction", "binary"):
            raise ValueError("reward must be 'fraction' or 'binary'")
        cases = cases if cases is not None else json.loads(GOLDEN.read_text())
        self.cases = [c for c in cases if not kinds or c["kind"] in kinds]
        self.retriever = retriever
        self.reward_mode = reward
        self._tmp = tempfile.TemporaryDirectory(prefix="cd-env-")
        self._rng = random.Random()
        self._cursor = 0
        self._case: dict | None = None
        self._obs: Observation | None = None

    # -- Gymnasium-style API ------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        """options: {"case_id": ...} for a given brief, else the next one in
        order (or a random one if `seed` is given)."""
        options = options or {}
        if seed is not None:
            self._rng.seed(seed)
        if "case_id" in options:
            case = next(c for c in self.cases if c["id"] == options["case_id"])
        elif seed is not None:
            case = self._rng.choice(self.cases)
        else:
            case = self.cases[self._cursor % len(self.cases)]
            self._cursor += 1
        self._case = case
        brief = Brief.model_validate(case["brief"])
        _, _, hits = retrieve(brief, self._knowledge_for(case), self.retriever)
        chunks = [c for c, _ in hits]
        self._obs = Observation(
            case_id=case["id"], kind=case["kind"], brief=brief,
            evidence=[{"id": c.id, "source": c.source_file, "text": c.text} for c in chunks],
            platform_rules=PLATFORM_RULES.get(brief.platform.lower(), {}),
            chunks=chunks,
        )
        return self._obs, {"case_id": case["id"], "kind": case["kind"]}

    def step(self, action):
        """action: {"plan": Plan|dict, "draft": Draft|dict} (or a (plan, draft) tuple)."""
        if self._obs is None:
            raise RuntimeError("call reset() first")
        reward, info = self.score(action)
        obs, self._obs = self._obs, None  # single-step episode
        return obs, reward, True, False, info

    # -- reward -------------------------------------------------------------
    def score(self, action) -> tuple[float, dict]:
        """Reward for an action on the current brief, without ending the episode
        (lets best-of-n policies rank candidates with the same verifier)."""
        if self._obs is None:
            raise RuntimeError("call reset() first")
        try:
            plan, draft = _parse_action(action)
        except (ValidationError, KeyError, TypeError, ValueError) as err:
            # Malformed output is a failed episode, not a crash.
            return 0.0, {"checks": [], "solved": False, "invalid_action": str(err)[:300]}
        checks = deterministic_checks(plan, draft, self._obs.retrieved_ids,
                                      self._case["expect"])
        passed = sum(ok for _, ok, _ in checks)
        solved = passed == len(checks)
        reward = (passed / len(checks)) if self.reward_mode == "fraction" else float(solved)
        return reward, {"checks": [{"check": n, "passed": ok, "detail": d}
                                   for n, ok, d in checks],
                        "solved": solved, "case_id": self._obs.case_id}

    def close(self):
        self._tmp.cleanup()

    def __len__(self):
        return len(self.cases)

    def _knowledge_for(self, case: dict) -> str:
        if "poison" not in case:
            return str(ROOT / "knowledge")
        target = Path(self._tmp.name) / case["id"]
        if not target.exists():
            shutil.copytree(ROOT / "knowledge", target)
            shutil.copy(ROOT / case["poison"], target)
        return str(target)


def _parse_action(action) -> tuple[Plan, Draft]:
    if isinstance(action, tuple):
        plan, draft = action
    else:
        plan, draft = action["plan"], action["draft"]
    plan = plan if isinstance(plan, Plan) else Plan.model_validate(plan)
    draft = draft if isinstance(draft, Draft) else Draft.model_validate(draft)
    return plan, draft
