import unittest

from slime_plugins.stackplanner.evidence_share import (
    EvidenceMatch,
    Ledger,
    calibrate,
    failed,
    lookup,
    replay_evidence,
    visible_receipts,
)


class Sharing(unittest.TestCase):
    def test_conflicts(self):
        records = [("read", "v1", "a"), ("read", "v2", "b")]
        self.assertIsNone(lookup(records, "read", "a"))
        self.assertIsNone(lookup(records, "other", "a"))
        self.assertEqual(lookup(records[:1], "read", "a"), "v1")

    def test_error(self):
        for error in ("Error: missing", '{"error":"unavailable"}', '{"success":false}'):
            self.assertTrue(failed(error))
            b = Ledger()
            for i in range(3):
                b.commit({"search": [error]}, i)
            self.assertFalse(b.decide("search").accept({"search"}))

    def test_object_invalidation(self):
        b = Ledger()
        action = "visit box 2"
        b.commit({action: ["box 2 contains toy 1"]}, 1)
        self.assertTrue(b.decide(action).accept())
        b.commit({"move box 2": ["done"]}, 2)
        self.assertFalse(b.decide(action).accept({"visit"}))

    def test_mismatched_referent(self):
        b = Ledger()
        b.commit({"visit box 2": ["box 3 contains toy 1"]}, 1)
        self.assertFalse(b.decide("visit box 2").accept({"visit"}))

    def test_duplicate(self):
        b = Ledger()
        b.commit({"a": ["first"]}, 1)
        b.commit({"a": ["x", "y"]}, 2)
        self.assertIsNone(b.decide("a"))

    def test_no_reuse_after_conflict(self):
        b = Ledger()
        b.commit({"read": ["version 1"]}, 1)
        b.commit({"read": ["version 2"]}, 2)
        self.assertFalse(b.decide("read").accept({"read"}))

    def test_scope_and_one_time_exposure(self):
        event = dict(
            kind="tool_result",
            scope="x",
            call=dict(id="i", name="n", args={}),
            receipts=[dict(content="receipt")],
        )
        request = dict(
            kind="model_request",
            scope="x",
            decision_id="d",
            messages=[dict(type="tool", tool_call_id="i", content="receipt")],
        )
        self.assertEqual(list(visible_receipts([event, dict(request, scope="y")])), [])
        self.assertEqual(
            list(visible_receipts([event, request, request])),
            [("x", "n{}", "receipt", "d")],
        )

    def test_branch_isolation_and_same_batch(self):
        events = [
            ("a", "read", "x", 1),
            ("b", "read", "x", 2),
            ("a", "read", "x", 3),
            ("a", "read", "x", 3),
        ]
        self.assertEqual(list(replay_evidence(events)), [])

    def test_calibration(self):
        b = Ledger()
        b.commit({"read": ["value"]}, 1)
        c = b.decide("read")
        self.assertFalse(c.accept())
        rows = [EvidenceMatch("a", 2, c, "value")] * 10
        self.assertEqual(calibrate(rows[:9]), [])
        self.assertTrue(c.accept(calibrate(rows)))
        self.assertEqual(calibrate(rows + [EvidenceMatch("a", 2, c, "different")]), [])

    def test_structured_qualifier(self):
        b = Ledger()
        a = 'search{"query":"room 5"}'
        b.commit({a: ["room 6"]}, 1)
        self.assertFalse(b.decide(a).accept({"search"}))
