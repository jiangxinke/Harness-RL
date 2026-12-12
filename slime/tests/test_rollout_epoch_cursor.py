"""Small prompt sets must yield complete batches across epoch boundaries."""

from types import SimpleNamespace

import pytest

from slime.rollout.data_source import RolloutDataSourceWithBuffer
from slime.utils.types import Sample

NUM_GPUS = 0


class TinyDataset:
    def __init__(self, size):
        self.samples = [Sample(prompt=str(i)) for i in range(size)]

    def __len__(self):
        return len(self.samples)

    def shuffle(self, epoch):
        self.samples.sort(key=lambda sample: sample.prompt, reverse=bool(epoch % 2))


def source(size=2, shuffle=False):
    args = SimpleNamespace(
        rollout_global_dataset=True, prompt_data=None, buffer_filter_path=None,
        n_samples_per_prompt=2, rollout_shuffle=shuffle,
    )
    data = RolloutDataSourceWithBuffer(args)
    data.dataset = TinyDataset(size)
    return data


@pytest.mark.parametrize("shuffle", [False, True])
def test_multi_epoch_batch_matches_single_group_reads_and_resume(shuffle):
    data = source(shuffle=shuffle)
    reference = source(shuffle=shuffle)
    data.add_samples(data.get_samples(1))
    groups = data.get_samples(7)
    assert groups == [reference.get_samples(1)[0] for _ in range(7)]
    assert [sample.index for group in groups for sample in group] == list(range(14))
    assert (data.epoch_id, data.sample_offset) == (3, 1)
    restored = source(shuffle=shuffle)
    restored.load_state_dict(data.state_dict())
    assert restored.get_samples(5) == [reference.get_samples(1)[0] for _ in range(5)]
    assert (restored.epoch_id, restored.sample_offset) == (5, 2)


def test_empty_source_does_not_spin_or_advance():
    data = source(size=0)
    assert data.get_samples(0) == []
    with pytest.raises(ValueError, match="empty"):
        data.get_samples(1)
    assert data.state_dict() == source(size=0).state_dict()


def test_negative_request_cannot_drain_buffer():
    data = source()
    data.add_samples(data.get_samples(2))
    before = data.state_dict()
    with pytest.raises(ValueError, match="negative"):
        data.get_samples(-1)
    assert data.state_dict() == before
