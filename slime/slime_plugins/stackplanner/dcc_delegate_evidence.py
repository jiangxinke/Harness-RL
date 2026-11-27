"""Read source references from text actually delivered to Central."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


_OPEN = "<dcc_evidence>"
_CLOSE = "</dcc_evidence>"
_SPACE = re.compile(r"\s*")


@dataclass(frozen=True, slots=True)
class DelegatedEvidence:
    source: str
    line: int
    quote: str


def _unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate DCC evidence field")
    return record


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


_DECODER = json.JSONDecoder(object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)


def delegated_evidence(text: str) -> tuple[DelegatedEvidence, ...]:
    """Parse complete evidence blocks in the visible payload.

    The caller must check every reference against its registered source and
    accept only payloads the Central model actually received.
    """
    found: dict[DelegatedEvidence, None] = {}
    cursor = 0
    while (opening := text.find(_OPEN, cursor)) != -1:
        cursor = opening + len(_OPEN)
        try:
            records, end = _DECODER.raw_decode(text, _SPACE.match(text, cursor).end())
        except (ValueError, RecursionError):
            continue
        closing = _SPACE.match(text, end).end()
        if not text.startswith(_CLOSE, closing):
            continue
        cursor = closing + len(_CLOSE)
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict) or record.keys() != {"source", "line", "quote"}:
                continue
            source, line, quote = record["source"], record["line"], record["quote"]
            if not isinstance(source, str) or not source.strip() or "\n" in source or "\r" in source or type(line) is not int or line <= 0 or not isinstance(quote, str) or not quote.strip() or "\0" in source or "\0" in quote:
                continue
            try:
                source.encode("utf-8")
                quote.encode("utf-8")
            except UnicodeEncodeError:
                continue
            found[DelegatedEvidence(source.strip(), line, quote)] = None
    return tuple(found)
