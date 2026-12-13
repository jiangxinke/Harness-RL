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
