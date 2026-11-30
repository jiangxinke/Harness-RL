"""Exercise the actual native fresh-turn boundary, not a local prompt mirror."""

import copy

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from deerflow.sp.middlewares.task_memory_middleware import (
    _isolate_fresh_turn_messages,
    _latest_visible_user_message,
)
from slime_plugins.stackplanner.prompt_guidance import attach_public_guidance


def test_legacy_prelude_is_dropped_and_inline_guidance_survives_native_boundary():
    guidance = "Verify the candidate before final delivery."
    task = HumanMessage(content="Audit the supplied complete document.", id="task-id", additional_kwargs={"public": True})
    system = SystemMessage(content="Native system instructions.")
    original = {"messages": [system, task], "sp_task_contract": {"immutable": True}}
    before = copy.deepcopy(original)
    legacy = _isolate_fresh_turn_messages([system, HumanMessage(content=guidance), task])
    assert guidance not in " ".join(str(m.content) for m in legacy)
    fixed = attach_public_guidance(original, guidance)
    survived = _isolate_fresh_turn_messages(fixed["messages"])
    latest = _latest_visible_user_message({"messages": survived})
    assert latest.content == guidance + "\n\n" + task.content
    assert latest.id == "task-id"
    assert latest.additional_kwargs == task.additional_kwargs
    assert fixed["sp_task_contract"] == original["sp_task_contract"]
    assert original == before
    assert len(survived) == 2


def test_rich_content_keeps_original_blocks_and_existing_history_unchanged():
    blocks = [{"type": "text", "text": "Original task."}, {"type": "image_url", "image_url": {"url": "fixture"}}]
    original = {"messages": [HumanMessage(content="Earlier user turn."), HumanMessage(content=blocks)]}
    before = copy.deepcopy(original)
    fixed = attach_public_guidance(original, "Public workflow.")
    assert fixed["messages"][-1].content == [{"type": "text", "text": "Public workflow.\n\n"}, *blocks]
    assert original == before
    assert fixed["messages"][0] == original["messages"][0]


def test_empty_guidance_is_a_noop_and_missing_task_fails_explicitly():
    inputs = {"messages": []}
    assert attach_public_guidance(inputs, " \n") is inputs
    with pytest.raises(ValueError, match="existing visible human"):
        attach_public_guidance(inputs, "Public workflow.")
