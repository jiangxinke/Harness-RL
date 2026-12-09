"""Episode-bound observation of native decisions and DeepSeek Chat Completions."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from contextvars import ContextVar

from deerflow.sp.training_trace import current_decision
from langchain_core.callbacks import BaseCallbackHandler


class ReferenceTrace(BaseCallbackHandler):
    run_inline = True

    def __init__(self, path, episode_id, credential):
        self.credential = credential
        self.path = path
        self.episode_id = episode_id
        self.lock = threading.Lock()
        self.index = 0
        self.active = True
        self.totals = Counter()
        self.reported = Counter()
        self.responses = 0
        self.inflight = set()
        self.started = time.monotonic()
        self.invocation = ContextVar(f"reference_call_{episode_id}", default=None)
        self.requests = set()
        self.wire = set()
        self.missing = set()
        self.roles = {}
        self.scopes = set()
        self.ended = set()

    def __call__(self, event):
        with self.lock:
            if not self.active:
                return
            self._write(event)

    def _write(self, event):
        decision = event.get("decision_id")
        kind = event["kind"]
        if kind == "model_request":
            self.requests.add(decision)
            self.roles[decision] = event["role"]
            self.scopes.add(event["scope"])
            if any(
                r["origin_decision_id"] is None for r in event["first_visible_receipts"]
            ):
                self.missing.add("receipt_owner_unknown")
        elif kind == "provider_request" and decision:
            if "messages" in event["request"]:
                self.wire.add(decision)
        elif kind == "provider_start":
            self.inflight.add(event["invocation_id"])
        elif kind in {"provider_response", "provider_error"}:
            self.inflight.discard(event["invocation_id"])
        elif kind == "scope_end":
            self.ended.add(event["scope"])
        elif kind in {"tool_result", "tool_start"} and decision is None:
            self.missing.add("receipt_owner_unknown")
        envelope = dict(
            event,
            event_index=self.index,
            episode_id=self.episode_id,
            elapsed_seconds=time.monotonic() - self.started,
        )
        try:
            encoded = json.dumps(envelope, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            self.missing.add("unserializable_trace_event")
            encoded = json.dumps(
                dict(
                    kind="missing_event",
                    original_kind=kind,
                    decision_id=decision,
                    event_index=self.index,
                    episode_id=self.episode_id,
                )
            )
        if self.credential and self.credential != "EMPTY":
            secret = json.dumps(self.credential, ensure_ascii=False)[1:-1]
            if secret in encoded and len(secret) >= 6:
                encoded = encoded.replace(secret, "[REDACTED]")
                self.missing.add("redacted_trace_content")
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
        self.index += 1

    def on_chat_model_start(
        self, serialized, messages, *, run_id, metadata=None, **kwargs
    ):
        self.invocation.set(str(run_id))
        decision = current_decision.get()
        self(
            dict(
                kind="provider_start",
                invocation_id=str(run_id),
                decision_id=decision,
                role=self.roles.get(decision),
                source=(metadata or {}).get("lc_source"),
            )
        )

    def payload(self, payload):
        keys = (
            "model",
            "messages",
            "tools",
            "tool_choice",
            "temperature",
            "top_p",
            "seed",
            "max_tokens",
            "max_completion_tokens",
            "stop",
            "frequency_penalty",
            "presence_penalty",
            "parallel_tool_calls",
            "reasoning_effort",
            "response_format",
            "stream",
        )
        visible = {k: payload[k] for k in keys if k in payload}
        extra = payload.get("extra_body") or {}
        if "thinking" in extra:
            visible["thinking"] = extra["thinking"]
        self(
            dict(
                kind="provider_request",
                decision_id=current_decision.get(),
                invocation_id=self.invocation.get(),
                request=visible,
            )
        )

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = (response.llm_output or {}).get("token_usage") or {}
        normalized = {}
        messages = []
        for group in response.generations:
            for generation in group:
                msg = generation.message
                meta = msg.response_metadata
                usage = usage or meta.get("token_usage") or {}
                normalized = msg.usage_metadata or {}
                messages.append(
                    dict(
                        content=msg.content,
                        tool_calls=msg.tool_calls,
                        finish_reason=meta.get("finish_reason")
                        or (generation.generation_info or {}).get("finish_reason"),
                    )
                )
        detail = usage.get("prompt_tokens_details") or {}
        counts = {
            "input_tokens": usage.get("prompt_tokens", normalized.get("input_tokens")),
            "cache_hit_tokens": usage.get(
                "prompt_cache_hit_tokens",
                detail.get(
                    "cached_tokens",
                    (normalized.get("input_token_details") or {}).get("cache_read"),
                ),
            ),
            "cache_miss_tokens": usage.get("prompt_cache_miss_tokens"),
            "output_tokens": usage.get(
                "completion_tokens", normalized.get("output_tokens")
            ),
        }
        with self.lock:
            if not self.active:
                return
            self.responses += 1
            for key, value in counts.items():
                if isinstance(value, int):
                    self.totals[key] += value
                    self.reported[key] += 1
            self._write(
                dict(
                    kind="provider_response",
                    invocation_id=str(run_id),
                    decision_id=current_decision.get(),
                    model=(response.llm_output or {}).get("model_name"),
                    messages=messages,
                    usage=counts,
                )
            )

    def on_llm_error(self, error, *, run_id, **kwargs):
        self(
            dict(
                kind="provider_error",
                invocation_id=str(run_id),
                decision_id=current_decision.get(),
                error_type=type(error).__name__,
            )
        )

    def close(self):
        with self.lock:
            if self.inflight:
                self.missing.add("provider_outcome_unavailable")
            if not self.requests or self.requests - self.wire:
                self.missing.add("effective_request_unavailable")
            for scope in sorted(self.scopes - self.ended):
                self._write(
                    dict(
                        kind="scope_end",
                        scope=scope,
                        status="unknown",
                        stop_reason="scope_end_unavailable",
                    )
                )
                self.missing.add("scope_end_unavailable")
            self.active = False
        return dict(
            model_responses=self.responses,
            observed_token_totals=dict(self.totals),
            responses_reporting_field=dict(self.reported),
            missing=sorted(self.missing),
        )
