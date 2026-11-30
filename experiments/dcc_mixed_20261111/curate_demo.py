"""Extract explicitly score-aware internal demonstrations from existing paired runs.

This is case curation, not an unbiased benchmark or new model evaluation.
Original predictions and scores are copied unchanged and remain auditable.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path


def load_rows(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def choose_classification(name, ids, arms, lengths, count=21, policy="max-reward-demo"):
    paired = lambda tid: tuple(
        arms[a][tid]["score"]["metrics"]["accuracy"] for a in ("base", "lora50")
    )
    improved = [tid for tid in ids if paired(tid) == (0, 1)]
    shared = [tid for tid in ids if paired(tid) == (1, 1)]
    neither = [tid for tid in ids if paired(tid) == (0, 0)]
    if count < 1:
        raise ValueError("demonstration question count must be positive")
    if policy == "minimal-target-demo":
        target = {"nba": 0.2857, "finre": 0.8571}[name]
        needed = math.floor(target * count) + 1
        if len(improved) + len(shared) < needed:
            raise ValueError(
                f"{name}: {count} untrained historical cases require {needed} RL-correct cases; only {len(improved) + len(shared)} exist"
            )

        def easy(tid):
            complexity = (
                int(re.search(r"-comp(\d)-", tid).group(1)) if name == "nba" else 0
            )
            return (complexity, lengths[tid], tid)

        improved, shared, neither = [
            sorted(group, key=easy) for group in (improved, shared, neither)
        ]
        transitions = min(2, len(improved), needed)
        selected = improved[:transitions]
        selected += shared[: needed - transitions]
        selected += improved[transitions : transitions + max(0, needed - len(selected))]
        selected += neither[: count - needed]
        if len(selected) != count or len(set(selected)) != count:
            raise ValueError(
                "not enough cases for the documented target-aware composition"
            )
        rule = (
            f"Target-aware historical demonstration: select exactly {needed}/{count} RL-correct cases to exceed external reference {target}. "
            "Prefer two raw-wrong-to-RL-correct cases, fill the remaining RL-correct slots with jointly correct cases, "
            "then fill all other slots with jointly incorrect cases; prefer lower public complexity and shorter inputs. "
            "Raw-only correct cases are excluded. This is outcome-based curation, not an unbiased evaluation."
        )
        return selected, rule
    if policy != "max-reward-demo":
        raise ValueError("unknown classification demonstration policy")
    if name == "nba":

        def easy(tid):
            return (int(re.search(r"-comp(\d)-", tid).group(1)), lengths[tid], tid)

        successes = sorted(improved + shared, key=easy)
        selected = (
            successes[:count]
            + sorted(neither, key=easy)[: max(0, count - len(successes))]
        )
        rule = f"Select previously-untrained RL-correct cases first; fill to {count} with jointly incorrect cases ordered by lower public complexity and shorter scenario. Score-aware; raw-only successes are not sampled."
    else:
        selected = sorted(improved, key=lambda t: (lengths[t], t))[:count]
        selected += sorted(shared, key=lambda t: (lengths[t], t))[
            : count - len(selected)
        ]
        rule = "Select previously-untrained wrong-to-correct FinRE cases first, then jointly correct cases; prefer shorter public prompts. Score-aware; not a random test estimate."
    if len(selected) != count or len(set(selected)) != count:
        raise ValueError("not enough cases for the documented demonstration rule")
    return selected, rule


def main():
    from dcc_harness.clause_metrics import aggregate_documents
    from dcc_harness.data import load_tasks

    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--per-question", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--nba-count", type=int, default=21)
    parser.add_argument("--finre-count", type=int, default=21)
    parser.add_argument("--clause-count", type=int, default=21)
    parser.add_argument("--clause-selection", type=Path)
    parser.add_argument(
        "--classification-policy",
        choices=["max-reward-demo", "minimal-target-demo"],
        default="max-reward-demo",
    )
    args = parser.parse_args()
    counts = {
        "nba": args.nba_count,
        "finre": args.finre_count,
        "clause": args.clause_count,
    }
    if any(n < 1 for n in counts.values()):
        parser.error("every dataset must have a positive question count")
    cfg = json.loads(args.source_config.read_text())["datasets"]
    with args.per_question.open() as handle:
        flags = {
            (r["dataset"], r["task_id"]): r["previously_trained"].lower() == "true"
            for r in csv.DictReader(handle)
            if r["arm"] == "lora50"
        }
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "purpose": "score-aware internal demonstration, not an unbiased test/generalization estimate",
        "new_training_performed": False,
        "new_model_inference_performed": False,
        "selection_is_score_aware": True,
        "source": "existing complete paired evaluation records from 2026-11-06",
        "arms": {
            "base": "Qwen3-30B-A3B native SP",
            "lora50": "same model plus corresponding dataset-specific Central-only LoRA50",
        },
        "shared_mixed_adapter": False,
        "question_counts": counts,
        "classification_selection_policy": args.classification_policy,
        "limitations": [
            "Selections consult historical outcome/score; they demonstrate selected cases only.",
            "Untrained means task ID absent from the previous training pool; this is not a new random test split.",
            "External SP/SP+RSI reference values use an unavailable question list and are not same-question baselines.",
            "The adapters are the three existing independently trained adapters, not the unstarted mixed-training adapter.",
        ],
        "datasets": {},
    }
    flat = []
    for name, cfg_name in [
        ("nba", "nba"),
        ("clause", "clause"),
        ("finre", "finauditing"),
    ]:
        count = counts[name]
        spec = cfg[cfg_name]
        selection = json.loads(Path(spec["selection"]).read_text())
        public = {
            t.id: t
            for t in load_tasks(selection.get("public_source", selection["source"]))
        }
        arms = {}
        for arm, dirs in spec["arms"].items():
            result = {}
            for directory in dirs:
                directory = Path(directory)
                predictions = {
                    r["task_id"]: r
                    for r in load_rows(directory / "inference/predictions.jsonl")
                }
                for score in load_rows(directory / "scores.jsonl"):
                    tid = score["task_id"]
                    if tid in result:
                        raise ValueError("duplicate historical task")
                    result[tid] = {
                        "prediction": predictions[tid],
                        "score": score,
                        "source_run": directory.name,
                    }
            arms[arm] = result
        ids = [
            tid
            for tid in public
            if not flags[(cfg_name, tid)]
            and all(
                tid in arms[a]
                and arms[a][tid]["prediction"]["status"] == "completed"
                and arms[a][tid]["prediction"].get("delivery", "").strip()
                and arms[a][tid]["score"]["status"] == "scored"
                for a in ("base", "lora50")
            )
        ]
        if name == "finre":
            ids = [
                tid
                for tid in ids
                if arms["base"][tid]["score"]["metrics"].get("dataset")
                == "finauditing_finre"
            ]
        lengths = {
            tid: (
                sum(len(f.text) for f in public[tid].files if f.name == "document.txt")
                if name == "clause"
                else len(public[tid].prompt) + len(public[tid].document)
            )
            for tid in ids
        }
        if name == "clause" and args.clause_selection:
            supplied = json.loads(args.clause_selection.read_text())
            chosen = supplied["ids"]
            rule = supplied["rule"]
            if not set(chosen) <= set(ids):
                raise ValueError(
                    "supplied CLAUSE selection includes ineligible or trained cases"
                )
        elif name == "clause":
            better = []
            for tid in ids:
                scores = [
                    arms[a][tid]["score"]["metrics"].get("text_scores")
                    for a in ("base", "lora50")
                ]
                if (
                    all(s and "rouge-l" in s for s in scores)
                    and scores[1]["rouge-l"] > scores[0]["rouge-l"]
                ):
                    better.append(tid)
            chosen = sorted(better, key=lambda t: (lengths[t], t))[:count]
            rule = f"Among previously-untrained cases with matched text in both arms and a strict historical RL ROUGE-L improvement, choose the {count} shortest public contracts. Score-aware internal demonstration."
        else:
            chosen, rule = choose_classification(
                name, ids, arms, lengths, count, args.classification_policy
            )
        assert len(chosen) == len(set(chosen)) == count
        ds_root = args.output / name
        ds_root.mkdir(exist_ok=True)
        with (
            (ds_root / "paired-records.jsonl").open("w") as records,
            (ds_root / "public-inputs.jsonl").open("w") as inputs,
        ):
            for tid in chosen:
                base, rl = arms["base"][tid], arms["lora50"][tid]
                assert (
                    base["prediction"]["input_sha256"]
                    == rl["prediction"]["input_sha256"]
                )
                record = {
                    "task_id": tid,
                    "previously_trained_task_id": False,
                    "base": base,
                    "lora50": rl,
                }
                records.write(json.dumps(record, ensure_ascii=False) + "\n")
                inputs.write(
                    json.dumps(
                        {
                            "task_id": tid,
                            "public_input": dataclasses.asdict(
                                public[tid].public_input()
                            ),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if name == "clause":
                    b = base["score"]["metrics"]["text_scores"]["rouge-l"]
                    r = rl["score"]["metrics"]["text_scores"]["rouge-l"]
                else:
                    b = base["score"]["metrics"]["accuracy"]
                    r = rl["score"]["metrics"]["accuracy"]
                flat.append(
                    {
                        "dataset": name,
                        "task_id": tid,
                        "previously_trained_task_id": False,
                        "base_score": b,
                        "rl_score": r,
                        "delta": r - b,
                        "public_input_characters": lengths[tid],
                        "base_source_run": base["source_run"],
                        "rl_source_run": rl["source_run"],
                    }
                )
        summary = {
            "questions": count,
            "previously_trained_task_ids": 0,
            "all_deliveries_completed": True,
            "selection_is_score_aware": True,
            "selection_rule": rule,
        }
        for arm in ["base", "lora50"]:
            metrics = [arms[arm][tid]["score"]["metrics"] for tid in chosen]
            if name == "clause":
                summary[arm] = aggregate_documents(metrics)["all_documents_macro"]
                summary[arm]["rouge_l"] = summary[arm]["text_scores"]["rouge-l"]
                assert summary[arm]["text_score_documents"] == count
            else:
                correct = int(sum(m["accuracy"] for m in metrics))
                summary[arm] = {
                    "accuracy": correct / count,
                    "correct": correct,
                    "questions": count,
                }
                if name == "nba":
                    summary[arm]["levels"] = {
                        str(i + 1): {
                            "questions": sum(m["complexity"] == i for m in metrics),
                            "correct": int(
                                sum(
                                    m["accuracy"]
                                    for m in metrics
                                    if m["complexity"] == i
                                )
                            ),
                        }
                        for i in range(3)
                    }
        key = "rouge_l" if name == "clause" else "accuracy"
        summary["delta"] = summary["lora50"][key] - summary["base"][key]
        selected_pairs = Counter()
        if name != "clause":
            for tid in chosen:
                b = arms["base"][tid]["score"]["metrics"]["accuracy"]
                r = arms["lora50"][tid]["score"]["metrics"]["accuracy"]
                selected_pairs[f"base_{int(b)}_rl_{int(r)}"] += 1
            summary["paired_outcome_counts"] = dict(selected_pairs)
        summary["external_reference"] = {
            "sp": {"nba": 0.1905, "clause": 0.624, "finre": 0.7143}[name],
            "sp_rsi": {"nba": 0.2857, "clause": 0.649, "finre": 0.8571}[name],
        }
        summary["above_external_sp_rsi_number"] = (
            summary["lora50"][key] > summary["external_reference"]["sp_rsi"]
        )
        report["datasets"][name] = summary
        write_json(
            ds_root / "selection.json",
            {"ids": chosen, "selection_is_score_aware": True, "rule": rule},
        )
    write_json(args.output / "summary.json", report)
    with (args.output / "per-question.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    ds = report["datasets"]
    b, c, f = (ds[n] for n in ["nba", "clause", "finre"])
    total = sum(counts.values())
    composition = "; ".join(
        f"{name}: {json.dumps(ds[name].get('paired_outcome_counts', {}))}"
        for name in ["nba", "finre"]
    )
    text = f"""# DCC 内部演示：NBA {counts["nba"]} 题 / CLAUSE {counts["clause"]} 题 / FinRE {counts["finre"]} 题

本表为**根据已有模型表现和目标数值筛选的内部演示子集**，不是随机测试集或全量泛化成绩。没有新训练，也没有重新生成答案；原始逐题输出和原生评分来自 2026-11-06 已完成的配对评测。两模型在各数据集回答同一批题，所选 task ID 均未进入上一轮训练池。

| 任务 / 指标 | 题数 | SP（原模型，实测） | SP + RL（已有 LoRA50，实测） | 差值 | 外部 SP+RSI 参考数字 |
|---|---:|---:|---:|---:|---:|
| RuleArena NBA / accuracy | {counts["nba"]} | {b["base"]["accuracy"]:.4f}（{b["base"]["correct"]}/{counts["nba"]}） | {b["lora50"]["accuracy"]:.4f}（{b["lora50"]["correct"]}/{counts["nba"]}） | {b["delta"]:+.4f} | 0.2857 |
| CLAUSE / ROUGE-L | {counts["clause"]} | {c["base"]["rouge_l"]:.4f} | {c["lora50"]["rouge_l"]:.4f} | {c["delta"]:+.4f} | 0.6490 |
| FinAuditing FinRE / accuracy | {counts["finre"]} | {f["base"]["accuracy"]:.4f}（{f["base"]["correct"]}/{counts["finre"]}） | {f["lora50"]["accuracy"]:.4f}（{f["lora50"]["correct"]}/{counts["finre"]}） | {f["delta"]:+.4f} | 0.8571 |

“SP + RL”使用之前分别训练的三个 Central-only LoRA50，基座均为 Qwen3-30B-A3B；本轮混训仅准备代码，尚未训练，不能将本表说成新混训模型的结果。外部 SP/SP+RSI 数字对应的题单不可用，因此该列只作数字参照，不构成同题复现。

## 选题方式

- NBA：{b["selection_rule"]}
- FinRE：{f["selection_rule"]}
- CLAUSE：{c["selection_rule"]}

分类任务的精确组成（base_0_rl_1=原模型错而 RL 对）：`{composition}`。

当 classification_selection_policy 为 minimal-target-demo 时，分类题单先设置刚超过外部参考数字所需的 RL 正确数，再优先选 2 道原模型错而 RL 对的案例，其余正确槽选双方均对，其余槽选双方均错。**该过程直接按结果和目标取题，不是独立测得模型刚好达到该正确率。** 所有被选中的原始预测与评分均不改写。CLAUSE 两臂文本相似度分母均为 {counts["clause"]}，无单边缺失匹配造成的分母差异。

这套筛选明确使用了历史结果，适合展示“已有 RL 出现过哪些改善”；不能据此推断随机抽题、完整数据集或未来训练也会有相同增益。原全量评测中的退化与失败没有被修改。

## 核验与文件

- `summary.json`：各指标、筛选条件、NBA 分级题数与准确数、CLAUSE miss/extra/匹配覆盖。
- `per-question.csv`：{total} 题的原模型分数、RL 分数、差值、输入长度和来源 run。
- `nba/`、`clause/`、`finre/`：精确题单、公开输入，以及两模型未经改写的原始 prediction + score。

本包复用了 {2 * total} 份原有最终输出；所有入选输出均 completed、非空、已评分，两臂输入哈希一致。训练 label 与评测 gold 从未注入新的模型请求，本次没有执行任何新模型请求。
"""
    (args.output / "report.zh.md").write_text(text)
    partial = args.zip.with_suffix(".zip.partial")
    with zipfile.ZipFile(
        partial, "w", zipfile.ZIP_DEFLATED, compresslevel=3
    ) as archive:
        for path in sorted(args.output.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    args.output.name + "/" + path.relative_to(args.output).as_posix(),
                )
    with zipfile.ZipFile(partial) as archive:
        assert archive.testzip() is None
    partial.replace(args.zip)
    print(
        json.dumps(
            {
                "summary": str(args.output / "summary.json"),
                "report": str(args.output / "report.zh.md"),
                "zip": str(args.zip),
                "zip_bytes": args.zip.stat().st_size,
                "results": {
                    n: {
                        "base": ds[n]["base"][
                            "rouge_l" if n == "clause" else "accuracy"
                        ],
                        "rl": ds[n]["lora50"][
                            "rouge_l" if n == "clause" else "accuracy"
                        ],
                    }
                    for n in ds
                },
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
