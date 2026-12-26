"""Evaluate exact receipt reuse with two-fold, episode-level calibration."""

import json
from collections import Counter, defaultdict

from adapters import DATA, episodes
from slime_plugins.stackplanner.evidence_share import calibrate, failed, replay_evidence

NAMES = ("dcc", "wide", "alf")


def run():
    folds = [[], []]
    counts = Counter()
    for name in NAMES:
        for j, (_, _, events) in enumerate(episodes(name)):
            counts[name] += 1
            folds[j % 2].extend((name, match) for match in replay_evidence(events))
    approvals = [calibrate(match for _, match in fold) for fold in folds]
    results = {n: defaultdict(Counter) for n in NAMES}
    for i, fold in enumerate(folds):
        for name, match in fold:
            candidate, same = match.candidate, match.same
            row = results[name]
            clean = same and not failed(candidate.receipt.text)
            row["stats"]["pairs"] += 1
            row["stats"]["same_error"] += same and not clean
            row["stats"]["same_clean"] += clean
            decisions = dict(
                old=candidate.baseline,
                strict=candidate.accept(),
                calibrated=candidate.accept(approvals[1 - i]),
            )
            for key, accept in decisions.items():
                row[key]["accepted"] += accept
                row[key]["wrong"] += accept and not same
                row[key]["same_error"] += accept and same and not clean
                row[key]["clean_hit"] += accept and clean
    if not all(counts[n] for n in NAMES):
        raise ValueError("Missing dataset")
    return dict(episodes=counts, approved_by_training_fold=approvals, natural=results)


if __name__ == "__main__":
    report = run()
    (DATA / "natural.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
