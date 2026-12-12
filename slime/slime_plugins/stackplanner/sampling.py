"""Sampling checks shared by built-in hooks without loading the agent runtime."""

from collections.abc import Mapping
from typing import Any


def validate_builtin_sampling(args: Any, sampling_params: Mapping[str, Any], *, evaluation: bool = False) -> None:
    """Require untruncated training distributions until exact nucleus replay is available."""
    if not evaluation and (getattr(args, "rollout_top_p", 1.0) != 1.0 or sampling_params.get("top_p", 1.0) != 1.0):
        raise ValueError(
            "The built-in StackPlanner rollout currently requires top_p=1.0; "
            "it does not preserve the exact nucleus token metadata needed for training. "
            "A custom_generate_function may implement its own top-p replay support."
        )
