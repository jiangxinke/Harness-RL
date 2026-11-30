"""Validate one recorded harness intervention with a fixed policy and questions.

This is a harness-workflow ablation, not an additional RL gain. Paths, command
arrays and environment settings are private runtime configuration inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .review import execute, resolve_checkpoint, write_json
    from .selection import PROVENANCE_KEYS, choose_checkpoint, load_run
except ImportError:
    from review import execute, resolve_checkpoint, write_json
    from selection import PROVENANCE_KEYS, choose_checkpoint, load_run


def compare_manifests(reference, candidate, change_key="execution_guidance_sha256"):
    if change_key not in {"execution_guidance_sha256", "clause_quote_review", "clause_semantic_review", "clause_syntax_grammar", "harness_revision"}:
        raise ValueError("unsupported public harness intervention")
    reference = {"clause_syntax_grammar": False, **reference}
    candidate = {"clause_syntax_grammar": False, **candidate}
    if change_key == "harness_revision" and (not reference.get(change_key) or not candidate.get(change_key)):
        raise ValueError("harness ablation requires both recorded revisions")
    for key in PROVENANCE_KEYS:
        if key == change_key:
            continue
        if reference.get(key) != candidate.get(key):
            raise ValueError(f"workflow trial also changed {key}")
    if not reference.get("execution_guidance_sha256") or not candidate.get("execution_guidance_sha256"):
        raise ValueError("both workflows require recorded public guidance")
    if reference.get(change_key) == candidate.get(change_key):
        raise ValueError("workflow intervention did not change its recorded setting")
    for key in ("central_adapter", "frozen_model"):
        if not reference.get(key) or not candidate.get(key):
            raise ValueError("workflow ablation requires a fixed recorded policy and frozen model")


def run(config):
    root = Path(config["review_root"])
    root.mkdir(parents=True, exist_ok=True)
    manifest, baseline = load_run(Path(config["baseline"]))
    step = config["policy_step"]
    if type(step) is not int or step <= 0:
        raise ValueError("policy step must be positive")
    adapter = resolve_checkpoint(config["checkpoint_roots"], step)
    # Bind the original arm to an explicitly supplied reference checkpoint;
    # its published path may differ from the preferred local inference path.
    if manifest.get("central_adapter") != config["reference_adapter"]:
        raise ValueError("reference evaluation does not bind the requested policy")
    output = execute(config, config["candidate_name"], config["command"], adapter)
    trial_manifest, quality = load_run(output)
    if trial_manifest.get("central_adapter") != str(adapter):
        raise ValueError("workflow trial used a different checkpoint")
    change_key = config.get("change_key", "execution_guidance_sha256")
    compare_manifests(manifest, trial_manifest, change_key)
    candidate = {"step": step, "run_directory": str(output), "adapter": str(adapter), "quality": quality}
    selected = choose_checkpoint(baseline, [candidate])
    result = {"policy_step": step, "intervention": change_key + " only; no optimizer update",
              "reference": baseline, "candidate": candidate,
              "status": "workflow_improved_validation" if selected else "no_protected_validation_gain",
              "quality_delta": {key: (quality[key] or 0) - (baseline[key] or 0) for key in baseline},
              "selected": selected}
    write_json(root / "report.json", result)
    (root / "CLAUSE_WORKFLOW_TRIAL_COMPLETE").write_text(result["status"] + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    result = run(json.loads(args.config.read_text()))
    print(json.dumps({"status": result["status"]}))


if __name__ == "__main__":
    main()
