"""Select one shared checkpoint on validation, then evaluate the frozen test sets."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

NAMES = ("nba", "clause", "finre")


def primary(summary):
    return {name: summary[name]["rouge_l" if name == "clause" else "accuracy"] for name in NAMES}


def selection_key(summary, baseline):
    scores, base = primary(summary), primary(baseline)
    if any(scores[n] is None or base[n] is None for n in NAMES):
        raise ValueError("validation scoring must be complete before checkpoint selection")
    deltas = [scores[name] - base[name] for name in NAMES]
    protected = list(deltas)
    for key in ("rouge_l_all_questions_zero_for_no_match", "text_score_documents"):
        new, old = summary["clause"].get(key), baseline["clause"].get(key)
        if new is not None and old is not None:
            scale = baseline["clause"].get("questions", 21) if key == "text_score_documents" else 1
            protected.append((new - old) / scale)
    failures = sum(summary[name].get("empty_text", 0) for name in NAMES)
    # Protect the weakest dataset instead of letting one dataset hide another's regression.
    return (-failures, min(protected), sum(deltas) / len(deltas))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["output"])
    root.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(Path(cfg["baseline_validation"]).read_text())
    candidates, excluded = [], []
    for candidate in cfg["candidates"]:
        result = json.loads(Path(candidate["summary"]).read_text())
        try:
            key = selection_key(result, baseline)
        except ValueError as exc:
            excluded.append({"step": candidate["step"], "reason": str(exc)})
            continue
        candidates.append((key, candidate, result))
    if not candidates:
        raise RuntimeError("no checkpoint has complete validation scoring; diagnosis required")
    _, chosen, validation = max(candidates, key=lambda item: item[0])
    adapter = root / "selected-adapter"
    if not adapter.exists():
        shutil.copytree(chosen["adapter"], adapter)
    selection = {"chosen_step": chosen["step"], "adapter": str(adapter),
                 "selection_basis": "fewest empty outputs, greatest minimum validation gain including CLAUSE coverage/all-question ROUGE, then mean primary-metric gain; same checkpoint for all datasets",
                 "baseline": primary(baseline), "selected_validation": primary(validation),
                 "candidates": [{"step": c["step"], "metrics": primary(s), "selection_key": list(k)} for k, c, s in candidates],
                 "excluded_checkpoints": excluded}
    (root / "checkpoint-selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    subprocess.run([*cfg["evaluation_command"], "--adapter", str(adapter)], check=True)
    test = json.loads((root / "test/summary.json").read_text())
    base = json.loads(Path(cfg["baseline_test"]).read_text())
    actual, previous = primary(test), primary(base)
    report = {"training_steps": cfg["training_steps"], "selected_step": chosen["step"],
              "baseline_test": base, "mixed_rl_test": test,
              "paired_fixed_test_delta": {name: actual[name] - previous[name] if actual[name] is not None and previous[name] is not None else None for name in NAMES},
              "external_sp_rsi_targets": {"nba": 0.2857, "clause": 0.649, "finre": 0.8571},
              "selection": selection,
              "execution_guidance": cfg.get("execution_guidance", {}),
              "provenance": "fixed before inference; training excludes test and validation; external targets have different/unknown task lists"}
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(test[name]["empty_text"] or test[name]["scored"] != test[name]["questions"] for name in NAMES):
        (root / "status.json").write_text(json.dumps({
            "phase": "needs_diagnosis", "reason": "final evaluation contains empty or unscored deliveries; report preserved",
        }))
        raise RuntimeError("final delivery/scoring needs diagnosis; no completion marker committed")
    (root / "EXPERIMENT_COMPLETE").write_text("100 effective updates and final paired evaluation complete\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
