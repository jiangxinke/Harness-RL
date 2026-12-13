import asyncio
from types import SimpleNamespace

import pytest
import torch

from slime.rollout import sglang_rollout
from slime.rollout.data_source import RolloutDataSourceWithBuffer
from slime.utils.types import Sample

NUM_GPUS = 0


@pytest.fixture
def resume_request(monkeypatch):
    tokenizer = SimpleNamespace(decode=lambda tokens, **kwargs: "".join(map(str, tokens)))
    state = SimpleNamespace(tokenizer=tokenizer, processor=None)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    args = SimpleNamespace(
        ci_test=False, sglang_router_ip="worker.example", sglang_router_port=0, use_rollout_routing_replay=False
    )
    sample = Sample(
        tokens=[1, 2],
        response="a",
        response_length=1,
        loss_mask=[1],
        rollout_log_probs=[-0.1],
        weight_versions=["initial"],
        status=Sample.Status.ABORTED,
    )

    def resume(output):
        async def post(url, payload, **kwargs):
            assert payload["input_ids"] == [1, 2]
            return output

        monkeypatch.setattr(sglang_rollout, "post", post)
        return asyncio.run(sglang_rollout.generate(args, sample, {"max_new_tokens": 3}))

    return sample, resume


@pytest.mark.parametrize(
    "overrides",
    [
        {"output_token_logprobs": None},
        {"output_token_logprobs": []},
        {"output_token_logprobs": [[float("nan"), 3]]},
        {"output_token_logprobs": [[-0.2, True]]},
        {"output_token_logprobs": [[-0.2, -1]]},
        {"output_token_logprobs": [[-0.2, 3], [-0.3, 4], [-0.4, 5]]},
        {"output_token_logprobs_length": 2},
        {"completion_tokens": True},
        {"finish_reason": {"type": "unknown"}},
        {"top_p_token_ids": [3], "top_p_token_offsets": [0, 1, 2]},
        {
            "output_token_logprobs": [[-0.2, 3], [-0.3, 4]],
            "top_p_token_ids": [3],
            "top_p_token_offsets": [0, 2, 1],
        },
    ],
)
def test_invalid_continuation_preserves_prefix_for_retry(resume_request, overrides):
    sample, resume = resume_request
    meta = {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[-0.2, 3]], "weight_version": "next"}
    with pytest.raises((ValueError, RuntimeError)):
        resume({"text": "b", "meta_info": meta | overrides})
    assert sample.status is Sample.Status.ABORTED
    assert sample.response == "a" and sample.tokens == [1, 2]
    assert sample.response_length == 1 and sample.loss_mask == [1]
    assert sample.rollout_log_probs == [-0.1] and sample.weight_versions == ["initial"]
    assert resume({"text": "b", "meta_info": meta}) is sample
    assert sample.status is Sample.Status.COMPLETED
    assert sample.response == "ab" and sample.tokens == [1, 2, 3]
    assert sample.rollout_log_probs == [-0.1, -0.2] and sample.weight_versions == ["initial", "next"]


@pytest.mark.parametrize("pairs", [None, [], [[-0.2, 3]]])
def test_server_abort_can_retain_only_verified_tokens(resume_request, pairs):
    sample, resume = resume_request
    meta = {"finish_reason": {"type": "abort"}, "completion_tokens": int(bool(pairs))}
    if pairs is not None:
        meta["output_token_logprobs"] = pairs
    resume({"text": "b" if pairs else "", "meta_info": meta})
    assert sample.status is Sample.Status.ABORTED
    assert sample.response == ("ab" if pairs else "a")
    assert sample.tokens == ([1, 2, 3] if pairs else [1, 2])


def test_response_without_text_decodes_only_new_tokens(resume_request):
    sample, resume = resume_request
    meta = {"finish_reason": {"type": "length"}, "output_token_logprobs": [[-0.2, 3], [-0.3, 4]]}
    resume({"output_ids": [3, 4], "meta_info": meta})
    assert sample.response == "a34" and sample.status is Sample.Status.TRUNCATED


@pytest.mark.parametrize("generated,remaining", [(2, 3), (5, 0)])
def test_resumed_request_preserves_total_response_budget(monkeypatch, generated, remaining):
    state = SimpleNamespace(tokenizer=None, processor=None)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    captured = []

    async def post(url, payload, **kwargs):
        captured.append(payload)
        return {"text": "z", "meta_info": {"output_token_logprobs": [[-0.1, 99]], "finish_reason": {"type": "stop"}}}

    monkeypatch.setattr(sglang_rollout, "post", post)
    args = SimpleNamespace(
        ci_test=False,
        sglang_router_ip="worker.example",
        sglang_router_port=13000,
        use_rollout_routing_replay=False,
        rollout_top_p=1.0,
    )
    sample = Sample(
        tokens=[1] + [2] * generated,
        response="x" * generated,
        response_length=generated,
        rollout_log_probs=[-0.2] * generated,
        loss_mask=[1] * generated,
        status=Sample.Status.ABORTED,
    )
    sampling_params = {"max_new_tokens": 5}

    result = asyncio.run(sglang_rollout.generate(args, sample, sampling_params))

    assert sampling_params == {"max_new_tokens": 5}
    if remaining:
        assert captured[0]["sampling_params"]["max_new_tokens"] == remaining
        assert result.tokens == [1, 2, 2, 99]
        assert result.rollout_log_probs == [-0.2, -0.2, -0.1]
        assert result.loss_mask == [1, 1, 1]
    else:
        assert captured == []
        assert result.status == Sample.Status.TRUNCATED
        assert result.response_length == generated


def source_args(tmp_path, **overrides):
    values = dict(
        rollout_global_dataset=True,
        prompt_data=None,
        n_samples_per_prompt=2,
        buffer_filter_path=None,
        save=str(tmp_path),
        load=None,
        rollout_shuffle=False,
    )
    return SimpleNamespace(**(values | overrides))


def test_partial_buffer_and_cursor_survive_checkpoint(tmp_path):
    source = RolloutDataSourceWithBuffer(source_args(tmp_path))
    retained, consumed = source.get_samples(2)
    retained[0].tokens = [1, 2, 3]
    retained[0].response = "prefix"
    retained[0].response_length = 2
    retained[0].rollout_log_probs = [-0.2, -0.3]
    retained[0].loss_mask = [0, 1]
    retained[0].weight_versions = ["v7"]
    retained[0].session_id = "existing-request"
    retained[0].status = Sample.Status.ABORTED
    retained[0].metadata = {"completed_tool_calls": ["write-once"], "request_id": "request-1"}
    source.add_samples([retained])
    source.save(3)

    restored = RolloutDataSourceWithBuffer(source_args(tmp_path, load=str(tmp_path)))
    restored.load(3)

    resumed, fresh = restored.get_samples(2)
    assert [sample.to_dict() for sample in resumed] == [sample.to_dict() for sample in retained]
    assert [sample.index for sample in fresh] == [4, 5]
    assert fresh[0].group_index == 2
    assert restored.get_buffer_length() == 0
    assert all(sample.index not in [item.index for item in consumed] for sample in resumed + fresh)


def test_expanded_harness_groups_survive_checkpoint_without_replaying_tools(tmp_path):
    source = RolloutDataSourceWithBuffer(source_args(tmp_path))
    group = source.get_samples(1)[0]
    group[0].metadata = {"tool_result": {"side_effect_id": "once"}}
    expanded = [[group[0]], [group[1]]]
    source.add_samples([expanded])
    source.save(0)
    restored = RolloutDataSourceWithBuffer(source_args(tmp_path, load=str(tmp_path)))

    restored.load(0)

    result = restored.get_samples(1)[0]
    assert result[0][0].metadata == group[0].metadata
    assert [[sample.index for sample in branch] for branch in result] == [[0], [1]]


def test_failed_save_preserves_previous_cursor_and_buffer(tmp_path, monkeypatch):
    source = RolloutDataSourceWithBuffer(source_args(tmp_path))
    source.add_samples(source.get_samples(1))
    source.save(3)
    source.get_samples(2)
    folder = tmp_path / "rollout"
    committed = folder / "global_dataset_state_dict_3.pt"

    def interrupted_write(state, path):
        with open(path, "wb") as stream:
            stream.write(b"incomplete checkpoint")
        raise OSError("simulated storage failure")

    monkeypatch.setattr(torch, "save", interrupted_write)
    with pytest.raises(OSError, match="storage failure"):
        source.save(3)
    assert list(folder.iterdir()) == [committed]
    restored = RolloutDataSourceWithBuffer(source_args(tmp_path, load=str(tmp_path)))
    restored.load(3)
    assert restored.get_buffer_length() == 1
    assert [g[0].index for g in restored.get_samples(2)] == [0, 2]


def test_rejected_consumer_can_retry_loading_the_same_checkpoint(tmp_path):
    source = RolloutDataSourceWithBuffer(source_args(tmp_path))
    source.load_state_dict({"consumers": {"queue": {"offset": 23}}})

    def reject(state):
        raise ValueError("incompatible queue")

    with pytest.raises(ValueError, match="incompatible queue"):
        source.register_consumer("queue", SimpleNamespace(load_state_dict=reject))
    received = []
    source.register_consumer("queue", SimpleNamespace(load_state_dict=received.append))
    assert received == [{"offset": 23}]


def test_old_checkpoint_without_buffer_remains_loadable(tmp_path):
    checkpoint_dir = tmp_path / "rollout"
    checkpoint_dir.mkdir()
    torch.save(
        {"sample_offset": 0, "epoch_id": 0, "sample_group_index": 1, "sample_index": 2, "metadata": {}},
        checkpoint_dir / "global_dataset_state_dict_2.pt",
    )
    restored = RolloutDataSourceWithBuffer(source_args(tmp_path, load=str(tmp_path)))
    restored.load(2)

    assert [sample.index for sample in restored.get_samples(1)[0]] == [2, 3]


def test_snapshot_drains_consumers_before_cursor_and_restores_ready_work(tmp_path):
    source = RolloutDataSourceWithBuffer(source_args(tmp_path))
    events = []

    class Consumer:
        def pause(self):
            events.append("pause")
            self.ready = source.get_samples(1)
            return False

        def state_dict(self):
            events.append("snapshot")
            return {"ready": self.ready}

        def resume(self):
            events.append("resume")

    source.register_consumer("generic-harness", Consumer())
    snapshot = source.state_dict()
    restored = RolloutDataSourceWithBuffer(source_args(tmp_path))
    restored.load_state_dict(snapshot)
    assert restored.state_dict()["consumers"]["generic-harness"]["ready"][0][0].index == 0
    received = []
    restored.register_consumer("generic-harness", SimpleNamespace(load_state_dict=received.append))

    assert events == ["pause", "snapshot", "resume"]
    assert received[0]["ready"][0][0].index == 0
    assert restored.get_samples(1)[0][0].index == 2
    assert restored._restored_consumers == {}


@pytest.mark.parametrize("already_paused", [False, True])
def test_failed_snapshot_restores_previous_admission_state(tmp_path, already_paused):
    source = RolloutDataSourceWithBuffer(source_args(tmp_path))
    resumed = []

    def fail():
        raise RuntimeError("snapshot failed")

    consumer = SimpleNamespace(pause=lambda: already_paused, state_dict=fail, resume=lambda: resumed.append(True))
    source.register_consumer("generic-harness", consumer)

    with pytest.raises(RuntimeError, match="snapshot failed"):
        source.state_dict()

    assert resumed == ([] if already_paused else [True])
