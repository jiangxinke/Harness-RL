"""Per-delivery reward adapters for the native DCC benchmark releases.

Finite rollout rewards use RuleArena NBA answer accuracy, FinAuditing Starter
Kit FinRE accuracy, FinSM recall@20 and FinMR judge accuracy, and CLAUSE-EVAL3
sentence-alignment detection F1. Private annotations belong to this scoring
interface only.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.metadata
import json
import os
import pickle
import re
from functools import lru_cache
from pathlib import Path

from .rewards import RewardResult


_CODE_BLOCK = re.compile(r"^```[a-zA-Z0-9]*\n([\s\S]*?)\n```$", re.M)
_JSON_ARRAY = re.compile(r"\[[\s\S]*?\]")
_JSON_OBJECT = re.compile(r"\{[\s\S]*\}")
_FINRE_LABELS = {
    "reversal": "Reversal",
    "inappropriateness": "Inappropriateness",
    "combinationerr": "CombinationErr",
    "combination_err": "CombinationErr",
    "combination error": "CombinationErr",
    "combination": "CombinationErr",
}
_CLAUSE_PUNKT_SHA256 = "5cad3758596392364e3be9803dbd7ebeda384b68937b488a01365f5551bb942c"


def _json(text):
    try:
        return json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return None


def _unfence(text):
    match = _CODE_BLOCK.search(text.strip())
    return match[1].strip() if match else text.strip()


def _nba_score(gold, text):
    answer = gold.get("answer")
    if type(answer) is not bool:
        raise ValueError("RuleArena NBA requires a Boolean reference answer")
    target = "Answer: False"
    if answer:
        operation, team = gold.get("illegal_operation"), gold.get("problematic_team")
        if not isinstance(operation, str) or not isinstance(team, str) or not operation or not team:
            raise ValueError("RuleArena NBA reference is missing its operation or team")
        target = f"Answer: True. Illegal Operation: {operation}. Problematic Team: {team}"
    accuracy = float(target in text.replace("**", ""))
    return RewardResult(accuracy, {"accuracy": accuracy})


def _finre_label(text, *, prediction=False):
    if text is None:
        return None
    text = str(text).strip()
    if prediction:
        text = _unfence(text)
        if text.startswith(("{", "[")) and text.endswith(("}", "]")):
            decoded = _json(text)
            if isinstance(decoded, dict):
                for key in ("label", "prediction", "answer", "output"):
                    if isinstance(decoded.get(key), str):
                        text = decoded[key].strip()
                        break
            elif isinstance(decoded, list) and decoded:
                text = str(decoded[0]).strip()
        quoted = re.match(r"^[\'\"](.+)[\'\"]$", text)
        if quoted:
            text = quoted[1].strip()
        for alias, label in _FINRE_LABELS.items():
            if alias in text.lower():
                return label
    normalized = " ".join(re.sub(r"[^a-zA-Z_ ]+", "", text.lower()).split())
    return _FINRE_LABELS.get(normalized) or _FINRE_LABELS.get(normalized.replace(" ", ""))


def _finre_score(gold, text):
    reference = _finre_label(gold.get("answer"))
    if reference is None:
        raise ValueError("FinRE reference requires an official class")
    prediction = _finre_label(text, prediction=True)
    accuracy = float(prediction == reference)
    return RewardResult(accuracy, {"accuracy": accuracy, "prediction_valid": float(prediction is not None)})


def _finsm_score(gold, text):
    reference = gold.get("answer")
    if isinstance(reference, str):
        decoded = _json(reference)
        if decoded is None:
            try:
                decoded = ast.literal_eval(reference)
            except (SyntaxError, ValueError, RecursionError):
                raise ValueError("FinSM reference requires a list of tags") from None
        reference = decoded
    if not isinstance(reference, list) or any(not isinstance(item, str) for item in reference):
        raise ValueError("FinSM reference requires a list of tags")
    gold_tags = {item.strip() for item in reference if item.strip()}

    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```[a-zA-Z0-9]*\n", "", candidate)
        candidate = re.sub(r"\n```$", "", candidate).strip()
    prediction = _json(candidate)
    if not isinstance(prediction, list):
        match = _JSON_ARRAY.search(text)
        prediction = _json(match[0]) if match else None
        if match and prediction is None:
            prediction = _json(match[0].replace("'", '"'))
    tags = [str(item).strip() for item in prediction if str(item).strip()] if isinstance(prediction, list) else []
    matched = len(gold_tags.intersection(tags[:20]))
    recall = matched / len(gold_tags) if gold_tags else 0.0
    return RewardResult(recall, {"recall_at_20": recall, "hit_at_20": float(matched > 0)})


@lru_cache(maxsize=16)
def _load_judge(path):
    module, separator, name = path.replace(":", ".").rpartition(".")
    if not separator or not module or not name:
        raise ValueError("FinMR judge needs a module:function path")
    judge = getattr(importlib.import_module(module), name)
    if not callable(judge):
        raise ValueError("FinMR judge must be callable")
    return judge


# FinMR Starter Kit rubric, The-FinAI/FinAuditing at ccf99d9.
# Copyright (c) 2026 The Fin AI
# MIT License
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
# of the Software, and to permit persons to whom the Software is furnished to do
# so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
def _finmr_prompt(true_answer, pred_answer):
    return f"""Instruction: You are an evaluator. Your task is to judge whether the model’s output pred_answer is correct compared to the given true_answer.\x20
Follow the rules strictly:

Step 1 (Structure Check):
    Verify whether pred_answer has the same structure as true_answer. The required structure is a JSON object with exactly two keys:
        {{"extracted_value": <value>, "calculated_value": <value>}}
    Minor formatting differences (e.g., line breaks, indentation, whitespace) are acceptable.
    If the structure is invalid, output the label: S
    If valid, continue to Step 2

Step 2 (Extracted Value Check):
    Compare true_answer["extracted_value"] and pred_answer["extracted_value"] by their mathematical meaning, not their string form. For example, "-1,284" and "-1284" are considered equal.
    If they are not equal in numeric meaning, output the label: E
    If equal, continue to Step 3

Step 3 (Calculated Value Check):
    Compare true_answer["calculated_value"] and pred_answer["calculated_value"] strictly in numeric meaning. They must be exactly equal (zero tolerance).
    If they are not equal, output the label: C
    If equal, then everything is correct

Final Decision:
    If all three checks pass, output the label: A
Output only one label: S, E, C, or A. Do not explain your reasoning.

Input:
    true_answer = {true_answer}
    pred_answer = {pred_answer}
Output:
"""


def _finmr_score(gold, text, options):
    reference = gold.get("answer")
    if isinstance(reference, str):
        candidate = _unfence(reference)
        reference = _json(candidate)
        if not isinstance(reference, dict) and (match := _JSON_OBJECT.search(candidate)):
            reference = _json(match[0])
            if reference is None:
                reference = _json(match[0].replace("'", '"'))
    if not isinstance(reference, dict) or reference.keys() != {"extracted_value", "calculated_value"}:
        raise ValueError("FinMR reference requires extracted_value and calculated_value")
    path = options.get("finmr_judge")
    if not isinstance(path, str):
        raise ValueError("FinMR requires reward_config.finmr_judge (module:function)")
    judge = _load_judge(path)
    reference = {key: reference[key] for key in ("extracted_value", "calculated_value")}
    try:
        verdict = judge(_finmr_prompt(reference, text))
    except Exception:
        return RewardResult(0.0, {}, True, True, "FinMR judge request failed")
    label = re.search(r"\b([ASEC])\b", str(verdict).strip().upper())
    if label is None:
        return RewardResult(0.0, {}, True, True, "FinMR judge did not return A, S, E or C")
    accuracy = float(label[1] == "A")
    return RewardResult(accuracy, {
        "accuracy": accuracy,
        "structural_error": float(label[1] == "S"),
        "extraction_error": float(label[1] == "E"),
        "calculation_error": float(label[1] == "C"),
    })


@lru_cache(maxsize=8)
def _clause_tokenizer(path):
    data = path.read_bytes() if path.is_file() else b""
    if hashlib.sha256(data).hexdigest() != _CLAUSE_PUNKT_SHA256:
        raise ValueError("CLAUSE requires the protocol's pinned English Punkt data (clause_punkt_path)")
    if importlib.metadata.version("nltk") != "3.8.1":
        raise ValueError("CLAUSE sentence alignment requires nltk==3.8.1")
    # Deserialize only bytes matching the published protocol's exact digest.
    return pickle.loads(data).tokenize


def _clause_score(gold, text, options):
    if not isinstance(gold, list) or len(gold) != 1 or not isinstance(gold[0], dict):
        raise ValueError("CLAUSE reference requires one annotated document")
    annotations = gold[0].get("perturbation")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError("CLAUSE reference requires nonempty whole-document annotations")
    spans = []
    for item in annotations:
        if not isinstance(item, dict) or item.get("contradiction_exists") != "YES":
            raise ValueError("CLAUSE reference requires a whole-document contradiction annotation")
        explanation = item.get("explanation")
        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("CLAUSE reference annotation is missing an explanation")
        basis = [item.get(key) for key in ("changed_text", "contradicted_text")]
        if any(value is not None and not isinstance(value, str) for value in basis) or not any(
            value and value.strip() for value in basis
        ):
            raise ValueError("CLAUSE reference requires text spans")
        spans.append([value for value in basis if value])

    prediction = _json(text)
    if not isinstance(prediction, list) or any(
        not isinstance(item, dict) or item.keys() != {"text", "explanation"}
        or not isinstance(item["text"], str) or not item["text"].strip()
        or not isinstance(item["explanation"], str)
        for item in prediction
    ):
        return RewardResult(0.0, {"delivery_valid": 0.0})

    path = options.get("clause_punkt_path")
    root = os.environ.get("DCC_CLAUSE_RESOURCE_ROOT")
    if path is None and root:
        path = Path(root) / "nltk_data/tokenizers/punkt/PY3/english.pickle"
    if path is None:
        raise ValueError("CLAUSE requires clause_punkt_path or DCC_CLAUSE_RESOURCE_ROOT")
    tokenize = _clause_tokenizer(Path(path).resolve())

    def sentences(value):
        return {sentence.strip().lower() for sentence in tokenize(value) if sentence.strip()}

    references = [set().union(*(sentences(span) for span in defect)) for defect in spans]
    predictions = [sentences(item["text"]) for item in prediction]
    gold_sentences = set().union(*references)
    predicted_sentences = set().union(*predictions)
    # Every scored alignment component has at least one direct edge between a
    # gold span and a prediction. Its members are exactly the vertices with edges.
    matched_defects = sum(bool(reference & predicted_sentences) for reference in references)
    matched_predictions = sum(bool(candidate & gold_sentences) for candidate in predictions)
    recall = matched_defects / len(references)
    precision = matched_predictions / len(predictions) if predictions else 0.0
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return RewardResult(score, {
        "detection_f1": score,
        "precision": precision,
        "recall": recall,
        "false_negatives": float(len(references) - matched_defects),
        "false_positives": float(len(predictions) - matched_predictions),
        "delivery_valid": 1.0,
    })


def score_delivery(public_row, label_row, text, options=None) -> RewardResult:
    """Score an actual delivery against its paired private release row.

    FinMR's finmr_judge option names a synchronous prompt-to-verdict callable.
    CLAUSE's clause_punkt_path option points to the pinned English tokenizer data.
    """
    if any(not public_row.get(key) or public_row[key] != label_row.get(key) for key in ("id", "dataset", "split")):
        raise ValueError("DCC public sample and private label do not match")
    options = options or {}
    dataset, gold = public_row["dataset"], label_row["gold"]
    if dataset == "clause":
        return _clause_score(gold, text, options)
    if not isinstance(gold, dict):
        raise ValueError("DCC release requires an object reference")
    if dataset == "rulearena_nba":
        return _nba_score(gold, text)
    if dataset == "finauditing_finre":
        return _finre_score(gold, text)
    if dataset == "finauditing_finsm":
        return _finsm_score(gold, text)
    if dataset == "finauditing_finmr":
        return _finmr_score(gold, text, options)
    raise ValueError(f"Unsupported DCC terminal scorer for dataset {dataset!r}")
