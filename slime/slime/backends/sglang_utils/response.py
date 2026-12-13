"""Validate SGLang generation results before they become training targets."""

import math


def unpack_token_logprobs(data: dict, pairs: list) -> tuple[list[int], list[float]]:
    """Decode one response or stream chunk, checking independent IDs when present."""
    if not isinstance(pairs, list):
        raise RuntimeError("sglang output_token_logprobs must be a list")
    ids, log_probs = [], []
    for position, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            raise RuntimeError(f"sglang output_token_logprobs[{position}] must contain logprob and token id")
        logprob, token_id = pair[0], pair[1]
        if type(token_id) is not int or token_id < 0:
            raise RuntimeError(f"sglang output_token_logprobs[{position}] has invalid token id")
        if type(logprob) not in (int, float) or not math.isfinite(logprob):
            raise RuntimeError(f"sglang output_token_logprobs[{position}] has invalid log probability")
        ids.append(token_id)
        log_probs.append(float(logprob))

    if "output_ids" in data:
        reference = data["output_ids"]
        if not isinstance(reference, list):
            raise RuntimeError("sglang output_ids must be a list when supplied")
        if len(reference) != len(ids):
            raise RuntimeError("sglang output token/logprob count mismatch")
        for position, token_id in enumerate(reference):
            if type(token_id) is not int or token_id < 0:
                raise RuntimeError(f"sglang output_ids[{position}] has invalid token id")
            if token_id != ids[position]:
                raise RuntimeError(f"sglang output token/logprob id mismatch at output position {position}")
    return ids, log_probs


def parse_generate_response(data: dict, *, allow_abort: bool = False) -> tuple[list[int], list[float], str]:
    """Check a non-streaming /generate response. Only resumable rollouts can accept an abort."""
    if not isinstance(data, dict) or not isinstance(data.get("meta_info"), dict):
        raise RuntimeError("sglang response missing object meta_info")
    meta = data["meta_info"]
    reason = meta.get("finish_reason")
    finish = reason.get("type") if isinstance(reason, dict) else None
    pairs = meta.get("output_token_logprobs")
    if pairs is None:
        if not (allow_abort and finish == "abort" and not data.get("text")):
            raise RuntimeError("sglang response missing output_token_logprobs despite return_logprob=True")
        pairs = []
    ids, log_probs = unpack_token_logprobs(data, pairs)
    for key in ("completion_tokens", "output_token_logprobs_length"):
        if key in meta and (type(meta[key]) is not int or meta[key] != len(ids)):
            raise RuntimeError(f"sglang {key} must match the number of output token logprobs")
    if finish not in ("stop", "length") and not (allow_abort and finish == "abort"):
        raise RuntimeError("sglang response has incomplete or unsupported finish_reason")
    text = data.get("text")
    if text is not None and (not isinstance(text, str) or (text and not ids)):
        raise RuntimeError("sglang response has invalid text or text without output tokens")
    version = meta.get("weight_version")
    if version is not None and (type(version) not in (str, int) or version == ""):
        raise RuntimeError("sglang weight_version must be a nonempty string or integer")
    return ids, log_probs, finish
