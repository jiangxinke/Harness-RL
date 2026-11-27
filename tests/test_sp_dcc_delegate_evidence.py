from __future__ import annotations

import json

import pytest

from slime_plugins.stackplanner.dcc_delegate_evidence import (
    DelegatedEvidence,
    delegated_evidence,
)


def _block(rows):
    return f"<dcc_evidence>{json.dumps(rows)}</dcc_evidence>"


def test_delegated_evidence_keeps_literal_quotation_and_deduplicates():
    evidence = {
        "source": " /mnt/user-data/uploads/rules.txt ",
        "line": 2,
        "quote": " Rule  A\nnext line",
    }
    extra = {
        "source": "document-4",
        "line": 63,
        "quote": "The available balance is $50.",
    }
    text = f"Research summary. {_block([evidence, extra])}\n{_block([evidence])}"

    assert delegated_evidence(text) == (
        DelegatedEvidence("/mnt/user-data/uploads/rules.txt", 2, " Rule  A\nnext line"),
        DelegatedEvidence("document-4", 63, "The available balance is $50."),
    )


@pytest.mark.parametrize(
    "payload",
    [
        '["The available balance is $50."]',
        '{"source":"rules.txt","line":1,"quote":"quoted"}',
        '[{"source":"rules.txt","line":1,"line":2,"quote":"quoted"}]',
        '[{"source":"rules.txt","line":NaN,"quote":"quoted"}]',
        '[{"source":"rules.txt","line":1,"quote":"quoted"},]',
        '[{"source":"rules.txt","line":true,"quote":"quoted"}]',
        '[{"source":"rules.txt","line":0,"quote":"quoted"}]',
        '[{"source":"rules.txt","line":1,"quote":"quoted","unverified":true}]',
        '[{"source":"rules.txt","line":1,"quote":" "}]',
        '[{"source":"rules.txt","line":1,"quote":"\\ud800"}]',
    ],
)
def test_delegated_evidence_rejects_malformed_json_or_rows(payload):
    assert delegated_evidence(f"<dcc_evidence>{payload}</dcc_evidence>") == ()


def test_delegated_evidence_requires_tags_and_ignores_tags_within_quotes():
    record = {"source": "rules.txt", "line": 3, "quote": "Quoted literal."}
    text = _block([record])
    assert delegated_evidence(text.removesuffix("</dcc_evidence>")) == ()
    assert delegated_evidence(json.dumps([record])) == ()

    tagged_quote = {"source": "document-4", "line": 63, "quote": text}
    assert delegated_evidence(_block([tagged_quote])) == (
        DelegatedEvidence(**tagged_quote),
    )
