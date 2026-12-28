"""CPU contracts for exact StackPlanner rollout and SFT token supervision."""

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer

from slime.agent.adapters.openai import OpenAIAdapter
from slime.agent.sp_tito import build_session_prefix_tree_samples, exact_paths
from slime.agent.trajectory import ExactTrajectoryManager, TurnRecord
from slime.utils.types import Sample

from ._fakes import FakeSGLangServer


def record(manager, x, y, n, *, sid="s", finish="stop", **kwargs):
    turn = TurnRecord(x, y, finish, [-n / 10] * len(y), {"generation_call_id": [str(n)] * len(y), "weight_version": [n] * len(y)}, **kwargs)
    manager.record_turn(sid, turn=turn, prompt_messages=[{"role": "user", "content": str(n)}], response_message={"role": "assistant", "content": "not tokenized"})


def test_actor_and_sft_same_supervision_and_sibling_ownership():
    mgr = ExactTrajectoryManager()
    calls = [([1], [2]), ([1, 2, 3], [4, 5]), ([1, 2, 9], [6, 7]), ([1, 8], [3])]
    rows = []
    for n, (x, y) in enumerate(calls, 1):
        record(mgr, x, y, n)
        rows.append((n - 1, x, x + y, (len(x), len(x + y))))
    branches, stats = build_session_prefix_tree_samples(rows + [rows[0]])
    assert stats == dict(calls=4, branches=3, merged_calls=1)
    samples = mgr.get_trajectory("s", base_sample=Sample(index=6, group_index=2), reward=0.75)
    assert len(samples) == 3
    assert samples[0].loss_mask == [1, 0, 1, 1]
    assert samples[0].rollout_log_probs == [-0.1, 0.0, -0.2, -0.2]
    assert samples[0].train_metadata["weight_version"] == [1, None, 2, 2]
    assert samples[0].weight_versions == [1, 2]
    for sample, branch in zip(samples, branches, strict=True):
        assert sample.tokens == branch["input_ids"]
        assert sample.metadata["session_call_indices"] == branch["call_indices"]
        assert sample.metadata["supervised_spans"] == branch["supervised_spans"]
        assert sample.group_index == 2 and sample.rollout_id == 6 and sample.reward == 0.75
    assert not mgr.has_session("s")


def test_rewrite_duplicate_draws_replay_and_overflow():
    assert exact_paths([([1, 2], [3]), ([1], [2])]) == [[0], [1]]
    mgr = ExactTrajectoryManager()
    record(mgr, [1], [2, 3], 1)
    record(mgr, [1, 2, 4], [5], 2, finish="length")
    record(mgr, [1], [2, 3], 3)
    record(mgr, [1, 2, 3], [9], 4, replay={"rollout_routed_experts": [1, 2, 3]})
    record(mgr, [1], [9], 1, sid="other")
    out = mgr.get_trajectory("s", base_sample=Sample())
    assert [s.weight_versions for s in out] == [[1], [2], [3], [4]]
    assert out[1].status == Sample.Status.TRUNCATED
    assert out[3].rollout_routed_experts == [1, 2, 3]
    with pytest.raises(ValueError, match="budget"):
        mgr.get_trajectory("other", base_sample=Sample(), max_sample_tokens=1)
    assert not mgr.has_session("other")
    assert exact_paths([([1], [2, 3]), ([1, 2], [3, 4])]) == [[0], [1]]


@pytest.mark.parametrize("bad", [TurnRecord([1], [2], "abort"), TurnRecord([1], [2], "stop"), TurnRecord([1], [2], "stop", [-1.0], {"x": []})])
def test_incomplete_session_cannot_leak_partial_training(bad):
    mgr = ExactTrajectoryManager()
    record(mgr, [1], [2], 1)
    with pytest.raises(ValueError):
        mgr.record_turn("s", turn=bad, prompt_messages=[{}], response_message=None)
    assert not mgr.has_session("s")


def test_actor_http_replay_system_tools_and_eos():
    class Tokenizer:
        eos_token_id = 99

        def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, enable_thinking):
            assert tokenize and add_generation_prompt and not enable_thinking
            assert messages[0] == {"role": "system", "content": "a\n\nb"}
            assert messages[2]["tool_calls"][0]["function"]["arguments"] == {"x": 1}
            assert messages[3]["tool_call_id"] == "c" and tools[0]["function"]["name"] == "read"
            return [11, 12]

        def decode(self, ids, **kwargs):
            return "ok" if ids == [13] else "ok<eos>"

    async def replay():
        traces = []
        async with FakeSGLangServer([[(-0.1, 13), (-0.2, 99)]]) as upstream:
            adapter = OpenAIAdapter(tokenizer=Tokenizer(), sglang_url=upstream.url, stackplanner_tito=True, interface_callback=traces.append)
            adapter.open_session("sid", sampling_defaults={"max_new_tokens": 5}, annotation_context={"role": "central", "episode_id": "e"})
            async with TestClient(TestServer(adapter.app)) as client:
                body = {
                    "model": "actor",
                    "messages": [
                        {"role": "system", "content": "a"},
                        {"role": "user", "content": "task"},
                        {"role": "system", "content": "b"},
                        {"role": "assistant", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": '{"x":1}'}}]},
                        {"role": "tool", "tool_call_id": "c", "content": "result"},
                    ],
                    "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}],
                }
                response = await client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer sid"})
                assert response.status == 200, await response.text()
                assert (await response.json())["choices"][0]["message"]["content"] == "ok"
                (sample,) = await adapter.finish_session("sid", base_sample=Sample(), reward=1.0)
            assert upstream.requests[0]["input_ids"] == [11, 12]
            assert traces[0]["session_call_index"] == 0 and traces[0]["role"] == "central"
            assert traces[0]["request"]["messages"] == body["messages"]
            assert traces[0]["response"]["content"] == "ok"
            assert sample.tokens == [11, 12, 13, 99] and sample.rollout_log_probs == [-0.1, -0.2]

    asyncio.run(replay())
