"""Bounded training-only classification credit; native evaluation is unchanged.

NBA partial credit uses the three original answer fields, not heuristic rule IDs
or an extra judge. FinRE partial credit distinguishes presentation errors from
dimensional errors. Every valid official success gets 1; incorrect answers get
at most 0.3. The v3 guard rejects ambiguous values despite substring matches.
Gold remains in the host-side native bundle and never becomes model feedback.
The historical v1/v2 entry points retain their original semantics. The explicit
v3 guard requires one canonical declaration and rejects alternatives inside a
field, which can otherwise exploit the native substring matcher.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace

from .rewards import EpisodeOutcome, RewardResult

FINRE_LABELS = ("Reversal", "Inappropriateness", "CombinationErr")


def _normalized(value):
    return " ".join(str(value).strip().rstrip(".").split()).casefold()


def _finre_label(text):
    value = text.strip()
    if value.startswith("```") and value.endswith("```"):
        lines = value.splitlines()
        value = "\n".join(lines[1:-1]).strip()

    def unique_keys(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError("duplicate answer key")
            result[key] = item
        return result

    try:
        decoded = json.loads(value, object_pairs_hook=unique_keys)
    except (ValueError, TypeError):
        decoded = value
    if isinstance(decoded, dict):
        if len(decoded) != 1 or next(iter(decoded)) not in {"label", "answer", "prediction", "output"}:
            return None
        decoded = next(iter(decoded.values()))
    if isinstance(decoded, list):
        if len(decoded) != 1:
            return None
        decoded = decoded[0]
    if not isinstance(decoded, str):
        return None
    value = decoded.strip().strip("\"'").casefold()
    return next((label for label in FINRE_LABELS if label.casefold() == value), None)


def _nba_fields(text):
    plain = text.replace("**", "")
    answers = re.findall(r"\bAnswer:\s*(True|False)\b", plain, flags=re.IGNORECASE)
    if len(answers) != 1:
        return None
    result = {"answer": answers[0].casefold() == "true"}
    for name, marker in (("illegal_operation", "Illegal Operation"), ("problematic_team", "Problematic Team")):
        values = re.findall(
            rf"\b{marker}:\s*(.*?)(?=\s*\b(?:Answer|Illegal Operation|Problematic Team):|$)",
            plain,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if len(values) > 1:
            return None
        result[name] = values[0].strip().rstrip(".").strip() if values else ""
    return result


def _nba_declaration_value(text, pattern):
    lines = text.lstrip().splitlines()
    if not lines:
        return None
    value = re.fullmatch(pattern + r"\.?", lines[0].strip(), flags=re.IGNORECASE)
    if value is None:
        return None
    # Explanatory paragraphs are not part of a field. Obvious continuation
    # lists remain declarations, however: "A\nor B" cannot become just "A".
    atom = r"(?:True|False|[A-Z])\b"
    for line in lines[1:]:
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        line = line.strip("()[]{}\"' \t\r")
        if (
            re.fullmatch(atom + r"\.?", line, flags=re.IGNORECASE)
            or re.match(
                rf"^(?:(?:and|or)\b|[/,;&])\s*(?:(?:Operation|Team)\s*:?\s*)?{atom}",
                line,
                flags=re.IGNORECASE,
            )
            or re.match(
                rf"^{atom}\s*(?:[/,;&]|\band\b|\bor\b)\s*{atom}",
                line,
                flags=re.IGNORECASE,
            )
        ):
            return None
    return value.group(1)


def _nba_consistent_fields(text):
    """Parse repeated complete declarations, never combine incomplete True blocks."""
    plain = text.replace("**", "")
    markers = list(re.finditer(
        r"\b(Answer|Illegal Operation|Problematic Team):", plain, flags=re.IGNORECASE
    ))
    names = {"answer": "answer", "illegal operation": "illegal_operation", "problematic team": "problematic_team"}
    declared = {name: set() for name in names.values()}
    blocks, block = [], None
    for index, marker in enumerate(markers):
        name = names[marker.group(1).casefold()]
        end = markers[index + 1].start() if index + 1 < len(markers) else len(plain)
        value = _nba_declaration_value(
            plain[marker.end():end], r"(True|False)" if name == "answer" else r"([A-Z])"
        )
        if value is None:
            return None
        value = value.casefold() == "true" if name == "answer" else value.upper()
        declared[name].add(value)
        if len(declared[name]) > 1:
            return None
        if name == "answer":
            if block is not None:
                blocks.append(block)
            block = {"answer": value}
        elif block is None:
            return None
        else:
            block[name] = value
    if block is None:
        return None
    blocks.append(block)
    decision = next(iter(declared["answer"]))
    if decision and any(
        not entry.get("illegal_operation") or not entry.get("problematic_team")
        for entry in blocks
    ):
        return None
    return {
        "answer": decision,
        "illegal_operation": next(iter(declared["illegal_operation"]), ""),
        "problematic_team": next(iter(declared["problematic_team"]), ""),
    }


def _nba_canonical_single_fields(text):
    plain = text.replace("**", "")
    markers = list(re.finditer(
        r"\b(Answer|Illegal Operation|Problematic Team):",
        plain, flags=re.IGNORECASE,
    ))
    names = [marker.group(1).casefold() for marker in markers]
    if names.count("answer") != 1 or any(names.count(name) > 1 for name in names):
        return None
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(plain)
        for line in plain[marker.end():end].lstrip().splitlines()[1:]:
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
            line = line.strip("()[]{}\"' .\t\r")
            if re.fullmatch(r"(?:(?:Team|Operation)\s*:?\s*)?(?:True|False|[A-Z])", line, flags=re.IGNORECASE):
                return None
    # This parser checks entire field values and continuation lines. A prefix
    # match such as "B/C" must not become the single selection "B".
    return _nba_consistent_fields(text)


def classification_partial_weight(dataset, partial_weight=None):
    if dataset not in {"rulearena_nba", "finauditing_finre"}:
        raise ValueError("classification shaping is restricted to NBA and FinRE")
    cap = 0.3 if dataset == "rulearena_nba" else 0.1
    weight = cap if partial_weight is None else partial_weight
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= cap:
        raise ValueError(f"{dataset} partial weight must be a finite fraction in [0, {cap}]")
    return float(weight)


def classification_credit(dataset, text, gold, accuracy, *, partial_weight=None, guard_protocol="single-fields-v1"):
    if guard_protocol not in ("single-fields-v1", "consistent-fields-v2", "canonical-single-fields-v3"):
        raise ValueError("unsupported classification guard protocol")
    weight = classification_partial_weight(dataset, partial_weight)
    if accuracy not in (0, 1):
        raise ValueError("native classification accuracy must be Boolean")
    components = {"accuracy": float(accuracy), "strict_success": 0.0, "answer_valid": 0.0, "partial_credit": 0.0}
    if dataset == "rulearena_nba":
        if type(gold.get("answer")) is not bool:
            raise ValueError("NBA gold decision must be Boolean")
        fields = (_nba_canonical_single_fields(text)
                  if guard_protocol == "canonical-single-fields-v3" else _nba_fields(text))
        if fields is None and accuracy == 1 and guard_protocol == "consistent-fields-v2":
            consistent = _nba_consistent_fields(text)
            if consistent is not None and consistent["answer"] == gold["answer"] and (
                not gold["answer"] or all(
                    _normalized(consistent[name]) == _normalized(gold.get(name, ""))
                    for name in ("illegal_operation", "problematic_team")
                )
            ):
                fields = consistent
        if fields is None:
            return 0.0, components
        decision = fields["answer"] == gold["answer"]
        operation = bool(decision and gold["answer"] and fields["illegal_operation"] and gold["illegal_operation"] and _normalized(fields["illegal_operation"]) == _normalized(gold["illegal_operation"]))
        team = bool(decision and gold["answer"] and fields["problematic_team"] and gold["problematic_team"] and _normalized(fields["problematic_team"]) == _normalized(gold["problematic_team"]))
        components.update(
            answer_valid=float(not fields["answer"] or bool(fields["illegal_operation"] and fields["problematic_team"])),
            decision_correct=float(decision),
            operation_correct=float(operation),
            team_correct=float(team),
        )
        partial = (float(decision) + float(operation) + float(team)) / 3 if gold["answer"] else 0.0
    else:
        label = _finre_label(text)
        target = gold.get("answer")
        if target not in FINRE_LABELS:
            raise ValueError("FinRE gold class is invalid")
        if label is None:
            return 0.0, components
        components["answer_valid"] = 1.0
        family_correct = (label == "CombinationErr") == (target == "CombinationErr")
        components["relation_family_correct"] = float(family_correct)
        partial = float(family_correct)
    value = 1.0 if accuracy else float(weight * partial)
    components["strict_success"] = float(value == 1)
    components["partial_credit"] = float(weight * partial) if not accuracy else 0.0
    return value, components


def _classification_reward(outcome: EpisodeOutcome, config: dict, guard_protocol: str) -> RewardResult:
    from .benchmark_data import _dcc_training_context, dcc_reward

    if set(config) - {"bundle", "datasets", "shaping"}:
        raise ValueError("unsupported classification reward option")
    shaping = config.get("shaping", {})
    if not isinstance(shaping, dict) or set(shaping) - {"partial_weight"}:
        raise ValueError("unsupported classification shaping configuration")
    native = dcc_reward(outcome, {key: value for key, value in config.items() if key != "shaping"})
    if native.infrastructure_failure or outcome.status != "completed" or not outcome.final_answer.strip():
        return native
    from dcc_harness.data import Task

    task = outcome.verifier["benchmark_task"]
    if isinstance(task, dict):
        task = Task.from_dict(task)
    context, _, _ = _dcc_training_context(config.get("bundle"), datasets=config.get("datasets"))
    dataset = task.metadata["dcc"]["dataset"]
    gold = context.resources["dcc"]["labels"][task.id]["gold"]
    value, components = classification_credit(
        dataset,
        outcome.final_answer,
        gold,
        native.value,
        partial_weight=shaping.get("partial_weight"),
        guard_protocol=guard_protocol,
    )
    detail = "classification-shaping-v1; native accuracy retained; bounded train-only field/family credit"
    if guard_protocol == "consistent-fields-v2":
        detail = "classification-shaping-v2; consistent-fields-v2; native accuracy retained; bounded train-only field/family credit"
    elif guard_protocol == "canonical-single-fields-v3":
        detail = "classification-shaping-v3; canonical-single-fields-v3; native accuracy retained; bounded train-only field/family credit"
    return replace(native, value=value, components={**native.components, **components}, detail=detail)


def classification_reward(outcome: EpisodeOutcome, config: dict) -> RewardResult:
    """Original v1 entry point and configuration contract."""
    return _classification_reward(outcome, config, "single-fields-v1")


def classification_reward_v2(outcome: EpisodeOutcome, config: dict) -> RewardResult:
    """Explicit v2 entry point; only native-correct consistent duplicates recover."""
    return _classification_reward(outcome, config, "consistent-fields-v2")


def classification_reward_v3(outcome: EpisodeOutcome, config: dict) -> RewardResult:
    """Explicit v3 entry point: one canonical NBA answer with no alternatives."""
    return _classification_reward(outcome, config, "canonical-single-fields-v3")
