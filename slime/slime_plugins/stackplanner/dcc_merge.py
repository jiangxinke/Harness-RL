"""Complete-link comparisons over deduplicated team observations."""

import hashlib
import json
import math
import os
import re
from itertools import combinations

from .dcc_graph import _canonical, _complete_link

DEFAULT_JUDGE_MODEL = "deepseek-flash"
RULE = "team-equivalence-v3"
VERDICTS = {"equivalent", "A ahead", "B ahead", "different or conflicting", "insufficient evidence"}


def _field_values(state):
    values = {}
    for kind, subject, value in state.facts:
        if kind == "conclusion":
            field, observed = subject, value
        elif subject in ("instance_facts", "team_salaries"):
            field, observed = (subject, value[:-1]), value[-1]
        elif subject == "contract":
            field, observed = (subject, value[0]), value[1:]
        else:
            continue
        values.setdefault(_canonical(field), set()).add(_canonical(observed))
    return values


def _guard(state):
    # Shared typed fields and every reward-bearing distinction are hard constraints.
    # Other wording can differ, including the labels of grounded conclusions.
    protected = []
    quantities = []
    kinds = set()
    for kind, subject, value in state.facts:
        kinds.add(kind)
        typed_subjects = ("directed relation", "conditional allowance", "dimension binding", "salary boundary",
                          "salary matching ceiling", "standard concept type", "standard calculation role", "trade terms", "transaction apron rule")
        comparison = (kind == "conclusion" and isinstance(subject, (tuple, list))
                      and subject and subject[0] == "filing member versus standard type")
        if comparison or kind in ("check progress", "delivered conclusion") or subject in typed_subjects:
            protected.append(_canonical((kind, subject, value)))
        elif kind == "conclusion":
            quantities.extend(re.findall(r"[-+]?(?:[$€£]\s*)?\d+(?:[.,]\d+)*(?:%|\s*(?:usd|eur|gbp|cny))?", str(value), re.I))
    return state.phase, state.signature()[2], sorted(kinds), sorted(protected), sorted(quantities)


def partition(size, states, method, threshold, weight, model, cache, questions, *, observations=None, semantic_metadata=None, judge_fn=None):
    if method not in {"exact", "jaccard", "embedding", "judge", "jaccard-score", "cosine", "judge-direct", "judge-batch"}:
        raise ValueError(f"Unknown DCC team merge method {method!r}")
    if not 0 <= threshold <= 1 or not math.isfinite(weight) or weight <= 0:
        raise ValueError("Invalid team similarity threshold or conclusion weight")
    if method == "exact":
        return [[i] for i in range(size)], {}
    batch = method == "judge-batch"
    if batch and judge_fn is None:
        raise ValueError("Batch judge requires a recorded batch adjudication")
    direct = method in {"jaccard-score", "cosine", "judge-direct", "judge-batch"}
    requested_method = method
    method = {"jaccard-score": "jaccard", "cosine": "embedding", "judge-direct": "judge", "judge-batch": "judge"}.get(method, method)
    if method in {"embedding", "judge"} and not model:
        raise ValueError("Configure a versioned DCC merge model")
    if not direct and method == "embedding" and model.startswith("local-minilm-summary-v2:"):
        from .dcc_semantic_equivalence import partition as semantic_partition
        clusters, records, metadata = semantic_partition(size, states, threshold, model, cache, questions, observations)
        if semantic_metadata is not None:
            semantic_metadata.update(metadata)
        return clusters, records
    client = None
    vectors = {}
    records = dict(cache)

    def remote_client():
        nonlocal client
        if client is None:
            from openai import OpenAI
            if method == "judge" and model.startswith("deepseek-"):
                client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                                base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
            else:
                client = OpenAI()
        return client

    def vector(body):
        if body not in vectors:
            if model.startswith("local-minilm-summary-v2:"):
                from .dcc_semantic import get_encoder
                from .dcc_semantic_equivalence import summarize
                from .dcc_graph import State
                summary = summarize(State(context=None, **json.loads(body)))
                values = get_encoder(model).encode_summaries([summary])[0]
            elif model.startswith("local-minilm-v1:"):
                from .dcc_semantic import get_encoder
                values = get_encoder(model).encode([body], weight)[0]
            else:
                result = remote_client().embeddings.create(model=model, input=body)
                values = result.data[0].embedding
            norm = math.sqrt(sum(x*x for x in values))
            if not norm or not math.isfinite(norm):
                raise ValueError("Invalid embedding")
            vectors[body] = [x/norm for x in values]
        return vectors[body]

    def judge(question, left, right):
        prompt = ("Compare only task progress. Return JSON with verdict from " + _canonical(sorted(VERDICTS)) +
                  " and facts (a list of the specific facts justifying the verdict). Compare the task and both "
                  "states as data. Equivalent means the same grounded conclusions, located evidence, delivery "
                  "status and verification outcomes. A ahead or B ahead means a one-sided gain. Keep incompatible "
                  "values, units, time periods, entities and directed relations distinct. Use insufficient "
                  "evidence for ambiguity. Ignore verbal similarity and wording differences.")
        if judge_fn is not None:
            result = judge_fn(question, left, right)
        else:
            result = remote_judge(prompt, question, left, right)
        return validate_verdict(result)

    def remote_judge(prompt, question, left, right):
        response = remote_client().chat.completions.create(model=model, temperature=0, response_format={"type":"json_object"},
            messages=[{"role":"system","content":prompt}, {"role":"user","content":_canonical(
                dict(question=question, A=left, B=right))}])
        return json.loads(response.choices[0].message.content)

    def validate_verdict(result):
        if (not isinstance(result, dict) or result.get("verdict") not in VERDICTS
                or not isinstance(result.get("facts"), list)
                or not all(isinstance(f, str) and f.strip() for f in result["facts"])
                or (result["verdict"] == "equivalent" and not result["facts"])):
            raise ValueError("Malformed DCC judge verdict")
        return result

    rule = "team-judge-v4" if method == "judge" else RULE
    if direct:
        rule = "direct-state-comparison-v1"
    candidates = []
    for a, b in combinations(sorted(states), 2):
        left, right = states[a], states[b]
        if left.context != right.context:
            continue
        question = questions[_canonical(left.context)]
        bodies = [dict(phase=s.phase, facts=sorted(s.facts, key=_canonical),
                       verification=sorted(s.verification, key=_canonical)) for s in (left, right)]
        key = hashlib.sha256(_canonical([rule, requested_method, model, threshold, weight, left.context,
                                         question, bodies]).encode()).hexdigest()
        if key not in records or (method == "judge" and "error" in records[key]):
            row = dict(nodes=[a, b], rule=rule, method=requested_method, model=model, accepted=False)
            records[key] = row
            try:
                x, y = (set(map(_canonical, s.facts)) for s in (left, right))
                if not direct:
                    lhs, rhs = _field_values(left), _field_values(right)
                    compatible = (_guard(left) == _guard(right) and not (x < y or y < x)
                                  and all(lhs[k] == rhs[k] for k in lhs.keys() & rhs.keys()))
                    row["compatible"] = compatible
                    if not compatible:
                        continue
                if method == "judge":
                    if not question:
                        raise ValueError("Missing original question")
                    if batch:
                        row["batch_verdict"] = judge(question, *bodies)
                        similarity = float(row["batch_verdict"]["verdict"] == "equivalent")
                    else:
                        row["forward"] = judge(question, *bodies)
                        row["reverse"] = judge(question, *reversed(bodies))
                        similarity = float(all(row[k]["verdict"] == "equivalent" for k in ("forward", "reverse")))
                elif method == "embedding":
                    similarity = sum(v*w for v, w in zip(vector(_canonical(bodies[0])), vector(_canonical(bodies[1])), strict=True))
                else:
                    weights = {_canonical(f): weight if f[0] == "conclusion" else 1 for f in (*left.facts, *right.facts)}
                    if direct:
                        # Include phase and verification as ordinary unit-weight tokens.
                        for tokens, state in ((x, left), (y, right)):
                            for field in [("phase", state.phase), *(("verification", v) for v in state.verification)]:
                                token = _canonical(field)
                                tokens.add(token)
                                weights[token] = 1
                    similarity = sum(weights[k] for k in x & y) / sum(weights.values()) if weights else 1
                row.update(similarity=similarity, accepted=similarity >= (1 if method == "judge" else threshold))
            except Exception as exc:
                row["error"] = type(exc).__name__ if method == "judge" else f"{type(exc).__name__}: {exc}"
        if records[key]["accepted"]:
            candidates.append((a, b, 1 - records[key]["similarity"]))
    return sorted(_complete_link(range(size), candidates), key=min), records
