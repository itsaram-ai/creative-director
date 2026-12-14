"""Policies for CreativeEnv.

ModelPolicy is the pipeline's planner + writer with no critic: one sampled
action per call. best_of_n draws n actions and keeps the one the verifiers
score highest (rejection sampling against a programmatic reward, the same
idea as sampling code until the unit tests pass).
"""

from __future__ import annotations

from dataclasses import dataclass

from src.agents import run_planner, run_writer
from src.llm_client import make_client


class ModelPolicy:
    def __init__(self, client=None):
        self.client = client if client is not None else make_client()

    def act(self, obs) -> dict:
        try:
            plan = run_planner(self.client, obs.brief, obs.chunks)
            draft = run_writer(self.client, obs.brief, plan)
        except Exception as err:  # noqa: BLE001 - a failed sample scores 0, not a crash
            return {"error": str(err)[:300]}
        return {"plan": plan, "draft": draft}


@dataclass
class Sample:
    action: dict
    reward: float
    info: dict


def sample_actions(policy, env, n: int) -> list[Sample]:
    """n independent actions for the env's current brief, each scored."""
    out = []
    for _ in range(n):
        action = policy.act(env._obs)
        reward, info = env.score(action)
        out.append(Sample(action, reward, info))
    return out


def best_of(samples: list[Sample], n: int) -> Sample:
    """Best of the first n samples (ties go to the earliest)."""
    return max(samples[:n], key=lambda s: s.reward)
