"""Dataset interfaces for one shared policy and separate native score reports."""

from __future__ import annotations

import dataclasses
import random
import re

FINRE_GUIDANCE = (
    "For FinRE, first resolve the two concepts' XBRL roles in the supplied US GAAP taxonomy. "
    "QName suffixes such as Axis, Domain, Member, and Abstract are useful initial hints, not substitutes for checking the taxonomy. "
    "Have the researcher state the concept roles and compare the filed relationship with the permitted reference relationship in working notes. "
    "Check dimensional axis/domain/member associations first: an impermissible member association belongs to CombinationErr. "
    "Do not call an axis/member permission problem Inappropriateness merely because its member is inappropriate. "
    "Inappropriateness concerns an element placed under an unsuitable abstract category. "
    "Reversal concerns a sibling-versus-child hierarchy redefinition. "
    "Classify the relationship of the two named QNames themselves, not an unrelated problem elsewhere in the filing. "
    "For two ordinary line-item concepts, compare their sibling versus parent/child hierarchy; "
    "for an element and an abstract category, compare the intended category placement; "
    "for an axis and a member, compare permitted dimensional membership. "
    "Before accepting a delegated label, independently check that its defining precondition holds for this pair. "
    "A generic claim that an element is inappropriate does not establish Inappropriateness: identify the named abstract category. "
    "Carry both original QNames and these distinctions into the delegation, search the definition and presentation evidence with the native scoped retrieval tool, "
    "and verify the category against the reference before finishing. Return exactly one prescribed label."
)


@dataclasses.dataclass(frozen=True)
class DatasetAdapter:
    name: str
    original_config: str
    rows_file: str
    evaluation_source: str
    scoring_source: str | None
    bundle: str | None
    metric: str
    target: float
    execution_guidance: str = ""

    def accepts(self, row):
        task = row["metadata"]["benchmark_task"]
        return (
            self.name != "finre"
            or task.get("metadata", {}).get("dcc", {}).get("dataset")
            == "finauditing_finre"
        )

    def stratum(self, task):
        if self.name == "nba":
            match = re.search(r"-comp(\d)-", task.id)
            if not match:
                raise ValueError("NBA task lacks its recorded complexity")
            return match.group(1)
        if self.name == "clause":
            return task.metadata.get("category", "unknown")
        return "finre"


ADAPTERS = (
    DatasetAdapter(
        "nba",
        "nba",
        "nba-train.jsonl",
        "nba-split/test/public/tasks.jsonl",
        None,
        "nba-split/test",
        "accuracy",
        0.2857,
    ),
    DatasetAdapter(
        "clause",
        "clause",
        "clause-train.jsonl",
        "clause/public/test.jsonl",
        "clause/private/test.jsonl",
        None,
        "rouge-l",
        0.649,
    ),
    DatasetAdapter(
        "finre",
        "finauditing",
        "finauditing-train.jsonl",
        "fin-split/test/public/tasks.jsonl",
        None,
        "fin-split/test",
        "accuracy",
        0.8571,
        FINRE_GUIDANCE,
    ),
)


def fixed_selection(tasks, adapter, seed, count=21):
    """Select before inference; no labels, predictions or scores are consulted."""
    tasks = [
        t
        for t in tasks
        if adapter.name != "finre"
        or t.metadata.get("dcc", {}).get("dataset") == "finauditing_finre"
    ]
    groups = {}
    for task in sorted(tasks, key=lambda x: x.id):
        groups.setdefault(adapter.stratum(task), []).append(task)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    names = sorted(groups)
    rng.shuffle(names)
    result = []
    while len(result) < count:
        progressed = False
        for name in names:
            if groups[name] and len(result) < count:
                result.append(groups[name].pop())
                progressed = True
        if not progressed:
            raise ValueError("insufficient evaluation tasks")
    return result


def exclude_evaluation_rows(rows, tasks):
    ids = {t.id for t in tasks}
    groups = {t.group_id for t in tasks if t.group_id}
    document_hashes = {
        t.metadata.get("input_sha256") for t in tasks if t.benchmark == "clause"
    }
    document_hashes.discard(None)
    result = []
    for row in rows:
        task = row["metadata"]["benchmark_task"]
        if (
            task["id"] in ids
            or task.get("group_id") in groups
            or (
                task.get("benchmark") == "clause"
                and task.get("metadata", {}).get("input_sha256") in document_hashes
            )
        ):
            continue
        result.append(row)
    return result
