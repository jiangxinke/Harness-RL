from __future__ import annotations

import pytest
import torch

from slime.agent.trajectory import TrajectoryManager, TurnRecord
from slime.utils.types import Sample


def _base() -> Sample:
    return Sample(index=1, group_index=0, rollout_id=1, prompt="prompt", label="label")


@pytest.mark.parametrize("second_prefix", [[1, 2, 3, 4], [1, 2, 8, 4]])
def test_r3_keeps_each_call_aligned_across_tool_turns_and_rewrites(second_prefix):
    manager = TrajectoryManager()
    prompt = [{"role": "user", "content": "question"}]
    answer = {"role": "assistant", "content": "search"}
    for ids, output, messages, reply, expert in (
        ([1, 2], [3], prompt, answer, 1),
        (second_prefix, [5, 6], prompt + [answer, {"role": "tool", "content": "result"}],
         {"role": "assistant", "content": "done"}, 2),
    ):
        manager.record_turn("sid", turn=TurnRecord(
            prompt_ids=ids, output_ids=output, output_log_probs=[-0.5] * len(output), finish_reason="stop",
            replay={"rollout_routed_experts": torch.full((len(ids) + len(output) - 1, 1, 1), expert, dtype=torch.int32)},
        ), prompt_messages=messages, response_message=reply)
    first, second = manager.get_trajectory("sid", base_sample=_base(), max_sample_tokens=5)
    assert first.tokens == [1, 2, 3] and first.loss_mask == [1]
    assert second.tokens == second_prefix + [5] and second.loss_mask == [1]
    assert first.rollout_routed_experts.flatten().tolist() == [1, 1]
    assert second.rollout_routed_experts.flatten().tolist() == [2] * 4
    assert first.rollout_id == second.rollout_id == 1


def test_token_metadata_follows_exact_generated_ids_into_sample():
    manager = TrajectoryManager()
    manager.record_turn(
        "sid",
        turn=TurnRecord(
            prompt_ids=[10],
            output_ids=[20, 21],
            output_log_probs=[-0.1, -0.2],
            finish_reason="stop",
            output_token_metadata={"capability_labels": ["action_choice", "shared_syntax"]},
        ),
        prompt_messages=[{"role": "user", "content": "prompt"}],
        response_message={"role": "assistant", "content": "answer"},
    )
    [sample] = manager.get_trajectory("sid", base_sample=_base())
    assert sample.train_metadata == {
        "capability_labels": ["action_choice", "shared_syntax"]
    }


def test_realign_masks_and_clears_replayed_token_metadata():
    manager = TrajectoryManager(fork_threshold_tokens=10)
    prompt = [{"role": "user", "content": "prompt"}]
    manager.record_turn(
        "sid",
        turn=TurnRecord(
            prompt_ids=[10],
            output_ids=[20, 21],
            output_log_probs=[-0.1, -0.2],
            finish_reason="tool_calls",
            output_token_metadata={"capability_labels": ["action_choice", "shared_syntax"]},
        ),
        prompt_messages=prompt,
        response_message={"role": "assistant", "content": "old"},
    )
    manager.record_turn(
        "sid",
        turn=TurnRecord(
            prompt_ids=[10, 20, 99],
            output_ids=[30],
            output_log_probs=[-0.3],
            finish_reason="stop",
            output_token_metadata={"capability_labels": ["user_output"]},
        ),
        prompt_messages=[*prompt, {"role": "assistant", "content": "old"}],
        response_message={"role": "assistant", "content": "new"},
    )
    [sample] = manager.get_trajectory("sid", base_sample=_base())
    assert sample.loss_mask == [0, 0, 1]
    assert sample.train_metadata == {
        "capability_labels": [None, None, "user_output"]
    }


def test_misaligned_turn_token_metadata_fails_closed():
    manager = TrajectoryManager()
    try:
        manager.record_turn(
            "sid",
            turn=TurnRecord(
                prompt_ids=[10],
                output_ids=[20, 21],
                output_token_metadata={"capability_labels": ["shared_syntax"]},
                finish_reason="stop",
            ),
            prompt_messages=[{"role": "user", "content": "prompt"}],
            response_message=None,
        )
    except ValueError as exc:
        assert "output_ids length" in str(exc)
    else:
        raise AssertionError("misaligned token metadata was accepted")


def _record(manager, sid, messages, prompt, reply, output):
    manager.record_turn(
        sid,
        turn=TurnRecord(
            prompt_ids=prompt,
            output_ids=output,
            output_log_probs=[-token / 100 for token in output],
            finish_reason="stop",
            output_token_metadata={"generation_call_id": [reply] * len(output), "weight_version": [7] * len(output)},
        ),
        prompt_messages=messages,
        response_message={"role": "assistant", "content": reply},
    )


@pytest.mark.parametrize("order", [("drift", "a", "b"), ("a", "drift", "b")])
def test_realign_leaves_shared_turn_for_first_faithful_sibling(order):
    manager = TrajectoryManager()
    messages = [{"role": "user", "content": "question"}]
    _record(manager, "sid", messages, [1], "search", [2, 3])
    for name in order:
        prefix = [1, 2, 9 if name == "drift" else 3, 4]
        history = [*messages, {"role": "assistant", "content": "search"}, {"role": "tool", "content": name}]
        _record(manager, "sid", history, prefix, name, [5])

    samples = manager.get_trajectory("sid", base_sample=_base())
    assert len(samples) == len(order)
    for name, sample in zip(order, samples, strict=True):
        owns_prefix = name == "a"
        assert sample.loss_mask == [int(owns_prefix), int(owns_prefix), 0, 1]
        assert sample.rollout_log_probs == ([-0.02, -0.03] if owns_prefix else [0.0, 0.0]) + [0.0, -0.05]
        assert sample.train_metadata["generation_call_id"] == ["search" if owns_prefix else None] * 2 + [None, name]
        assert sample.weight_versions == ([7, 7] if owns_prefix else [7])


@pytest.mark.parametrize("cap", [1, 2, 3, 4, 5])
def test_context_cap_never_exports_prompt_only_or_fully_masked_rows(cap):
    manager = TrajectoryManager()
    messages = [{"role": "user", "content": "question"}]
    _record(manager, "sid", messages, [1, 2], "search", [3, 4])
    for name in ("a", "b"):
        history = [*messages, {"role": "assistant", "content": "search"}, {"role": "tool", "content": name}]
        _record(manager, "sid", history, [1, 2, 3, 4, 5], name, [6])
    samples = manager.get_trajectory("sid", base_sample=_base(), max_sample_tokens=cap)
    if cap <= 2:
        assert samples == []
        return
    [sample] = samples
    assert sample.tokens == [1, 2, 3, 4, 5][:cap]
    assert sample.response_length == cap - 2
    assert sample.loss_mask == [1, 1, 0][: cap - 2]
    assert sample.rollout_log_probs == [-0.03, -0.04, 0.0][: cap - 2]
    assert sample.train_metadata["generation_call_id"] == ["search", "search", None][: cap - 2]
    assert sample.status == Sample.Status.TRUNCATED and sample.metadata["truncated"]


def test_exact_forest_gradient_matches_independent_calls_even_for_identical_role_prefixes():
    manager = TrajectoryManager(fork_threshold_tokens=0)
    question = [{"role": "user", "content": "question"}]
    history = [*question, {"role": "assistant", "content": "search"}]
    calls = [
        ("planner", question, [1], "search", [2, 3]),
        ("specialist", question, [1], "search", [2, 3]),
        ("planner", [*history, {"role": "tool", "content": "a"}], [1, 2, 3, 4], "a", [5]),
        ("planner", [*history, {"role": "tool", "content": "b"}], [1, 2, 3, 6], "b", [7]),
        ("planner", [*history, {"role": "tool", "content": "c"}], [1, 2, 9, 4], "c", [8]),
    ]
    for call in calls:
        _record(manager, *call)
    samples = [
        sample
        for sid in ("planner", "specialist")
        for sample in manager.get_trajectory(sid, base_sample=_base(), reward=1.0, extra_metadata={"role": sid})
    ]
    assert [s.metadata["role"] for s in samples] == ["planner"] * 3 + ["specialist"]
    assert all(s.rollout_id == 1 and s.reward == 1.0 for s in samples)

    # A tiny causal policy makes every target depend on its entire served prefix.
    def gradient(rows):
        policy = (torch.arange(100, dtype=torch.float64).reshape(10, 10) / 100).requires_grad_()
        total = 0
        for tokens, mask in rows:
            ids = torch.tensor(tokens)
            logits = policy[ids[:-1]].cumsum(0)[-len(mask):]
            losses = torch.nn.functional.cross_entropy(logits, ids[-len(mask):], reduction="none")
            total += (losses * torch.tensor(mask)).sum()
        return torch.autograd.grad(total, policy)[0]

    packed = [(s.tokens, s.loss_mask) for s in samples]
    separate = [(prompt + output, [1] * len(output)) for _, _, prompt, _, output in calls]
    torch.testing.assert_close(gradient(packed), gradient(separate), rtol=1e-12, atol=1e-12)


def test_long_tool_history_drains_without_recursion():
    manager = TrajectoryManager()
    messages = [{"role": "tool", "content": str(i)} for i in range(1500)]
    _record(manager, "sid", messages, [1] * len(messages), "done", [2])
    [sample] = manager.get_trajectory("sid", base_sample=_base())
    assert sample.loss_mask == [1]
