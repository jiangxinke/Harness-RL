"""SGLang SSE generation with retained partial prefixes.

Select ``generate_streaming`` as the custom generate function. Set
``sglang_incremental_streaming_output`` on args to match the server's
incremental streaming setting; cumulative output is the default.

The request abort contract is from THUDM/slime PR #2272. The outer rollout
must honor ``abort_mode = 'request'`` to cancel individual HTTP requests.
Only metadata received before cancellation can be retained. Empty top-p
spans represent metadata not received for a partial prefix.
"""

import asyncio
import json
from argparse import Namespace
from dataclasses import dataclass, field
from typing import Any

from slime.backends.sglang_utils.response import unpack_token_logprobs
from slime.rollout.sglang_rollout import GenerateState, _copy_response, _prepare_generate_payload
from slime.utils import http_utils
from slime.utils.trace_utils import build_sglang_meta_trace_attrs, trace_span
from slime.utils.types import Sample, _extract_rollout_top_p_token_data

__all__ = ["generate_streaming"]


async def _sse_chunks(response):
    data = []
    async for line in response.aiter_lines():
        if line:
            name, _, value = line.partition(":")
            if name == "data":
                data.append(value.removeprefix(" "))
            continue
        if not data:
            continue
        message = "\n".join(data)
        data.clear()
        if message.strip() == "[DONE]":
            return
        chunk = json.loads(message)
        if not isinstance(chunk, dict):
            raise ValueError("SGLang SSE data must be a JSON object.")
        yield chunk


@dataclass
class _StreamAccumulator:
    """Normalize the two wire modes into a validated snapshot of this call."""

    incremental: bool
    tokens: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    text: str = ""
    decode_text: bool = False
    top_p_ids: list[int] | None = None
    top_p_offsets: list[int] | None = None
    weight_version: str | None = None

    def add(self, chunk):
        meta = dict(chunk.get("meta_info") or {})
        length = meta.get("output_token_logprobs_length")
        if type(length) is not int or length < 0:
            raise ValueError("SGLang streaming responses must include a non-negative output_token_logprobs_length.")
        pairs = meta.get("output_token_logprobs")
        tokens, log_probs = unpack_token_logprobs(chunk, [] if pairs is None else pairs)
        previous_length = len(self.tokens)
        expected = previous_length + len(tokens) if self.incremental else len(tokens)
        if length != expected or length < previous_length:
            raise ValueError("SGLang streaming output has inconsistent output_token_logprobs_length or output mode.")
        if not self.incremental:
            if tokens[:previous_length] != self.tokens or log_probs[:previous_length] != self.log_probs:
                raise ValueError("SGLang cumulative stream changed the observed token/logprob prefix.")
            tokens, log_probs = tokens[previous_length:], log_probs[previous_length:]
        finish = meta.get("finish_reason")
        if finish is not None and (
            not isinstance(finish, dict) or finish.get("type") not in ("stop", "length", "abort")
        ):
            raise ValueError("SGLang streaming response has an invalid finish_reason.")
        version = meta.get("weight_version")
        if version is not None and self.weight_version is not None and version != self.weight_version:
            raise ValueError("SGLang weight_version changed within a streaming request.")
        text = chunk.get("text")
        if text is not None and not isinstance(text, str):
            raise ValueError("SGLang streaming text must be a string or null.")
        if not self.incremental and text is not None and not self.decode_text and not text.startswith(self.text):
            raise ValueError("SGLang cumulative stream changed the observed text prefix.")
        top_p = _extract_rollout_top_p_token_data(meta)
        if top_p is not None:
            ids, offsets = (value.tolist() for value in top_p)
            if len(offsets) == length + 1:
                self.top_p_ids, self.top_p_offsets = ids, offsets
            elif len(offsets) == len(tokens) + 1:
                base_ids = self.top_p_ids or []
                base_offsets = self.top_p_offsets or [0] * (previous_length + 1)
                self.top_p_ids = base_ids + ids
                self.top_p_offsets = base_offsets + [offset + len(base_ids) for offset in offsets[1:]]
            else:
                raise ValueError("SGLang top-p metadata must describe the chunk or the full response.")
        elif self.top_p_offsets is not None:
            self.top_p_offsets += [self.top_p_offsets[-1]] * len(tokens)
        self.tokens.extend(tokens)
        self.log_probs.extend(log_probs)
        if text is None:
            self.decode_text = self.decode_text or bool(tokens)
        elif self.incremental:
            self.text += text
        else:
            self.text = text
            self.decode_text = False
        if version is not None:
            self.weight_version = version
        return meta


def _apply_stream(args, sample, base, stream, meta, tokenizer, sampling_params):
    # After the first validated snapshot, plain text deltas need no prefix
    # copy. Keep the snapshot path for terminal accounting and replay metadata
    # that can replace earlier spans or fail validation.
    offset = sample.response_length - base.response_length
    if (
        offset > 0
        and not meta.get("finish_reason")
        and not stream.decode_text
        and stream.top_p_offsets is None
        and sample.rollout_top_p_token_offsets is None
        and "routed_experts" not in meta
        and sample.rollout_routed_experts is None
    ):
        sample.append_response_tokens(tokens=stream.tokens[offset:], log_probs=stream.log_probs[offset:])
        sample.response = (base.response or "") + stream.text
        if stream.weight_version is not None and len(sample.weight_versions) == len(base.weight_versions):
            sample.weight_versions.append(stream.weight_version)
        return

    result = _copy_response(base)
    meta = dict(meta)
    meta.pop("weight_version", None)
    if stream.top_p_ids is not None:
        meta["top_p_token_ids"] = stream.top_p_ids
        meta["top_p_token_offsets"] = stream.top_p_offsets
        if result.rollout_top_p_token_offsets is None and base.response_length:
            result.rollout_top_p_token_ids = []
            result.rollout_top_p_token_offsets = [0] * (base.response_length + 1)
    elif base.rollout_top_p_token_offsets is not None:
        meta["top_p_token_ids"] = []
        meta["top_p_token_offsets"] = [0] * (len(stream.tokens) + 1)
    text = (
        tokenizer.decode(stream.tokens, skip_special_tokens=sampling_params.get("skip_special_tokens", True))
        if stream.decode_text
        else stream.text
    )
    result.response = base.response or ""
    result.append_response_tokens(
        args,
        tokens=stream.tokens,
        log_probs=stream.log_probs,
        trainable=True,
        meta_info=meta,
        text=text,
        update_terminal_info=bool(meta.get("finish_reason")),
    )
    if stream.weight_version is not None:
        result.weight_versions.append(stream.weight_version)
    sample.__dict__.update(result.__dict__)


async def generate_streaming(args: Namespace, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
    """Apply each validated SSE event atomically and retain it on cancellation.

    ``max_new_tokens`` is the total response budget, including any prefix.
    Caller-owned sampling parameters are preserved across resumed calls.
    """
    state = GenerateState(args)
    payload = _prepare_generate_payload(args, sample, sampling_params, state)
    if payload is None:
        return sample
    payload["stream"] = True
    sampling_params = payload["sampling_params"]
    headers = None
    if sample.session_id and getattr(args, "router_policy", None) == "consistent_hashing":
        headers = {"X-SMG-Routing-Key": sample.session_id}
    base = _copy_response(sample)
    stream = _StreamAccumulator(incremental=getattr(args, "sglang_incremental_streaming_output", False))
    client = http_utils._http_client
    assert client is not None, "http client not initialized; call init_http_client first"
    terminal = False
    try:
        with trace_span(
            sample, "sglang_generate_stream", attrs={"max_new_tokens": sampling_params["max_new_tokens"]}
        ) as span:
            url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
            async with client.stream("POST", url, json=payload, headers=headers) as response:
                response.raise_for_status()
                async for chunk in _sse_chunks(response):
                    meta = stream.add(chunk)
                    if len(stream.tokens) > sampling_params["max_new_tokens"]:
                        raise ValueError("SGLang streaming response exceeded max_new_tokens.")
                    _apply_stream(args, sample, base, stream, meta, state.tokenizer, sampling_params)
                    terminal = bool(meta.get("finish_reason"))
                    if terminal:
                        span.update(build_sglang_meta_trace_attrs(meta))
                        break
                    if state.aborted:
                        sample.status = Sample.Status.ABORTED
                        return sample
        if not terminal:
            sample.status = Sample.Status.ABORTED
            if not state.aborted:
                raise RuntimeError("SGLang streaming response ended without a terminal finish_reason.")
    except (asyncio.CancelledError, Exception):
        sample.status = Sample.Status.ABORTED
        raise
    return sample


generate_streaming.abort_mode = "request"
generate_streaming.resume_mode = "token_prefix"
