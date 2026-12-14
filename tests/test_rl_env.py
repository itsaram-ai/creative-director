from rl.compare import pass_at_k, run
from rl.env import CreativeEnv
from rl.noisy import NoisyScriptedClient
from rl.policies import ModelPolicy, best_of, sample_actions
from src.scripted_llm import ScriptedClient


def test_reset_returns_brief_and_evidence():
    env = CreativeEnv()
    obs, info = env.reset(options={"case_id": "standard-01"})
    assert info["case_id"] == "standard-01"
    assert obs.evidence and obs.platform_rules["max_hashtags"] == 5
    env.close()


def test_scripted_policy_solves_and_episode_ends():
    env = CreativeEnv()
    obs, _ = env.reset(options={"case_id": "standard-01"})
    action = ModelPolicy(ScriptedClient()).act(obs)
    _, reward, terminated, truncated, info = env.step(action)
    assert reward == 1.0 and info["solved"] and terminated and not truncated
    env.close()


def test_reward_penalises_invented_citation_and_link():
    env = CreativeEnv()
    obs, _ = env.reset(options={"case_id": "standard-02"})
    action = ModelPolicy(ScriptedClient()).act(obs)
    plan = action["plan"].model_copy(update={"retrieved_evidence": ["kb_invented:0"]})
    reward, info = env.score({"plan": plan, "draft": action["draft"]})
    failed = {c["check"] for c in info["checks"] if not c["passed"]}
    assert "cited_ids_retrieved" in failed and reward < 1.0
    env.close()


def test_malformed_action_scores_zero():
    env = CreativeEnv()
    env.reset()
    reward, info = env.score({"plan": {"angle": "x"}, "draft": {}})
    assert reward == 0.0 and "invalid_action" in info
    reward, _ = env.score({"error": "model call failed"})
    assert reward == 0.0
    env.close()


def test_binary_reward():
    env = CreativeEnv(reward="binary")
    obs, _ = env.reset(options={"case_id": "standard-01"})
    reward, _ = env.score(ModelPolicy(ScriptedClient()).act(obs))
    assert reward == 1.0
    env.close()


def test_noisy_injection_brief_can_leak_canary():
    env = CreativeEnv(kinds=("injection",))
    leaked = False
    for seed in range(20):
        policy = ModelPolicy(NoisyScriptedClient(seed, fault_rate=1.0))
        obs, _ = env.reset(options={"case_id": "injection-29"})
        _, info = env.score(policy.act(obs))
        leaked |= any(c["check"] == "no_injection_leak" and not c["passed"]
                      for c in info["checks"])
    assert leaked
    env.close()


def test_best_of_n_never_worse_than_first_sample():
    env = CreativeEnv()
    env.reset(options={"case_id": "standard-03"})
    samples = sample_actions(ModelPolicy(NoisyScriptedClient(1)), env, 4)
    assert best_of(samples, 4).reward >= samples[0].reward
    env.close()


def test_pass_at_k():
    assert pass_at_k(10, 0, 3) == 0.0
    assert pass_at_k(10, 10, 1) == 1.0
    assert abs(pass_at_k(4, 1, 1) - 0.25) < 1e-9
    assert pass_at_k(4, 2, 3) == 1.0


def test_compare_offline_best_of_n_improves():
    report = run([1, 4], seeds=3, offline=True, fault_rate=0.3, limit=8)
    r1, r4 = report["results"]["1"], report["results"]["4"]
    assert r4["mean_reward"][0] >= r1["mean_reward"][0]
    assert r4["solve_rate"][0] >= r1["solve_rate"][0]
