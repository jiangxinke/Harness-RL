from dataclasses import dataclass
from typing import Any

from slime.utils.types import Sample


def iter_samples(value):
    """Walk plain or segmented Harness outputs without inventing lineage."""
    if isinstance(value, Sample):
        yield value
    elif isinstance(value, list):
        for child in value:
            yield from iter_samples(child)
    else:
        raise TypeError(f"Expected a Sample or nested list, got {type(value).__name__}")


@dataclass
class RolloutFnTrainOutput:
    samples: list[list[Sample]]
    metrics: dict[str, Any] = None


@dataclass
class RolloutFnEvalOutput:
    data: dict[str, dict[str, Any]]
    metrics: dict[str, Any] = None


def call_rollout_fn(fn, *args, evaluation: bool, **kwargs):
    output = fn(*args, **kwargs, evaluation=evaluation)

    # compatibility for legacy version
    if not isinstance(output, (RolloutFnTrainOutput, RolloutFnEvalOutput)):
        output = RolloutFnEvalOutput(data=output) if evaluation else RolloutFnTrainOutput(samples=output)

    return output
