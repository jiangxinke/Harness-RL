"""StackPlanner wire and exact-prefix contracts shared by SFT and online RL.

No dependency on a tokenizer library, SLIME training objects or GPU runtime.
Wire normalization follows HarnessSFT 1e5bb18; keep sampled tokens authoritative.
"""

from __future__ import annotations

import json
from typing import Any


def merge_leading_system_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Match `VllmChatModel._merge_vllm_system_messages` byte-for-byte."""
    systems = [m for m in messages if isinstance(m, dict) and m.get("role") == "system"]
    if not systems or (len(systems) == 1 and messages[0] is systems[0]):
        return list(messages)
    merged_content = "\n\n".join(str(m.get("content") or "") for m in systems)
    return [
        {**systems[0], "role": "system", "content": merged_content},
        *[m for m in messages if isinstance(m, dict) and m.get("role") != "system"],
    ]


def normalize_wire_message(m: dict[str, Any]) -> dict[str, Any]:
    role = str(m.get("role") or "user")
    raw_c = m.get("content", "")
    if isinstance(raw_c, list):
        parts = [p if isinstance(p, str) else str(p.get("text", "")) for p in raw_c if isinstance(p, str) or (isinstance(p, dict) and p.get("type") == "text")]
        content = "\n".join(parts)
    else:
        content = "" if raw_c is None else str(raw_c)

    out: dict[str, Any] = {"role": role, "content": content}
    if role == "assistant" and m.get("tool_calls"):
        norm_tcs = []
        for idx, tc in enumerate(m["tool_calls"]):
            fn = dict((tc or {}).get("function") or {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            fn["arguments"] = args
            norm_tcs.append(
                {
                    "id": str((tc or {}).get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": fn,
                }
            )
        out["tool_calls"] = norm_tcs
    elif role == "tool":
        if m.get("tool_call_id"):
            out["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name"):
            out["name"] = str(m["name"])
    return out


def render_prompt(tokenizer, messages, tools, *, enable_thinking=False):
    """Render the actual actor input, before any lossy history translation."""
    normalized = [normalize_wire_message(m) for m in messages if isinstance(m, dict)]
    encoded = tokenizer.apply_chat_template(
        merge_leading_system_messages(normalized),
        tools=tools or None,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)


def exact_paths(calls: list[tuple[list[int], list[int]]]) -> list[list[int]]:
    """Partition (prompt, output) into non-overlapping exact-prefix paths.

    A call owns a supervision span once. Another leaf already contains that
    history in its prompt, so it need not train or even replay the span. Equal
    outputs of distinct online invocations are *not* duplicate observations.
    """
    full = [prompt + output for prompt, output in calls]
    if any(not output for _, output in calls):
        raise ValueError("empty TITO output")
    paths: list[list[int]] = []
    # Start from longest leaves. Only attach before the *first prompt* on a
    # path: a match inside a later response would overlap supervision.
    for i in sorted(range(len(calls)), key=lambda k: (-len(full[k]), k)):
        for path in paths:
            if i >= path[-1]:  # A later retry cannot own an earlier call's prompt.
                continue
            prompt = calls[path[-1]][0]
            if len(full[i]) <= len(prompt) and prompt[: len(full[i])] == full[i]:
                path.append(i)
                break
        else:
            paths.append([i])
            paths.sort(key=lambda p: p[0])  # Earliest leaf owns a shared prefix, as in SFT.
    return [path[::-1] for path in paths]


def build_session_prefix_tree_samples(call_titos):
    """SFT adapter: deduplicate identical offline records, not online actions."""
    seen = set()
    rows = []
    for index, prompt, full, span in call_titos:
        if tuple(span) != (len(prompt), len(full)) or full[: len(prompt)] != prompt:
            raise ValueError("invalid Token-In prefix or output span")
        key = tuple(full)
        if key not in seen:
            seen.add(key)
            rows.append((index, prompt, full, span))
    branches = []
    for path in exact_paths([(x, z[len(x) :]) for _, x, z, _ in rows]):
        ids = rows[path[-1]][2]
        spans = [list(rows[i][3]) for i in path]
        branches.append(dict(input_ids=ids, supervised_spans=spans, call_indices=[rows[i][0] for i in path], seq_len=len(ids), supervised_tokens=sum(e - s for s, e in spans)))
    return branches, dict(calls=len(rows), branches=len(branches), merged_calls=len(rows) - len(branches))
