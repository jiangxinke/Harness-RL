"""Keep public workflow guidance in the native current user turn.

SP records the latest visible user message in authoritative task memory and
can isolate that turn after a terminal run. A separate preceding HumanMessage
is not reliably part of that persistent task or specialist handoff.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage

GUIDANCE_DELIVERY = "latest-user-inline-v1"


def attach_public_guidance(inputs, guidance):
    """Return copied inputs, preserving the original task, IDs and metadata.

    No task labels, source files, answer content or contracts are inspected.
    The guidance and original request share one user turn, so native fresh-turn
    isolation retains both without creating a synthetic follow-up user turn.
    """
    if not guidance or not guidance.strip():
        return inputs
    messages = list(inputs.get("messages", []))
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if (not isinstance(message, HumanMessage)
                or message.name == "sp_task_memory_context"
                or message.additional_kwargs.get("hide_from_ui") is True):
            continue
        prefix = guidance.strip() + "\n\n"
        if isinstance(message.content, str):
            content = prefix + message.content
        elif isinstance(message.content, list):
            content = [{"type": "text", "text": prefix}, *message.content]
        else:
            raise TypeError("public guidance requires string or block-list user content")
        messages[index] = message.model_copy(update={"content": content})
        return {**inputs, "messages": messages}
    raise ValueError("public guidance requires an existing visible human task")
