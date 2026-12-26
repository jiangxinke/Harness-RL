"""Evaluate local evidence lookup under four controlled perturbations."""

import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from adapters import DATA, windows
from slime_plugins.stackplanner.evidence_share import lookup

ROOT = Path(os.environ.get("MODEL_ROOT", "/data/sp/jxk/kbpo_knowledge_boundary/models"))
ATOM = "Extract one concrete fact from this observation, keeping names and numbers. Output just the fact."
SUMMARY = "Summarize the progress and current situation from this observation history. Output just a short summary."


def requests(rows):
    for row in rows:
        a, b, c = row["texts"]
        for text in (a, b, c):
            yield ATOM, text[:110]
        for history in ((a, b, c), (a, c), (b, c)):
            yield SUMMARY, "\n".join(x[:50] for x in history)


def infer(names):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = ROOT / "Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval()
    results = {}
    for name in names:
        rows = windows(name)
        items = list(dict.fromkeys(requests(rows)))
        outputs = []
        for prompt in [ATOM, SUMMARY]:
            inputs = [x for p, x in items if p == prompt]
            start = time.perf_counter()
            for k in range(0, len(inputs), 16):
                batch = inputs[k : k + 16]
                texts = [
                    tok.apply_chat_template(
                        [dict(role="user", content=prompt + "\n" + x)],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for x in batch
                ]
                t = tok(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=152,
                )
                with torch.inference_mode():
                    y = model.generate(**t, do_sample=False, max_new_tokens=12)
                outputs.extend(
                    [prompt, x, s.strip()]
                    for x, s in zip(
                        batch,
                        tok.batch_decode(
                            y[:, t.input_ids.shape[1] :], skip_special_tokens=True
                        ),
                    )
                )
            print(
                name, prompt[:8], len(inputs), time.perf_counter() - start, flush=True
            )
        results[name] = evaluate(rows, {(p, x): y for p, x, y in outputs})
    return results


def embedding(rows):
    import torch
    from transformers import AutoModel, AutoTokenizer

    path = ROOT / "all-MiniLM-L6-v2"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval()
    start = time.perf_counter()
    texts = [
        "\n".join(row["texts"][i][:50] for i in idx)
        for row in rows
        for idx in [(0, 1, 2), (0, 2), (1, 2)]
    ]
    inputs = tokenizer(
        texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
    )
    with torch.inference_mode():
        h = model(**inputs).last_hidden_state
        z = torch.nn.functional.normalize(
            (h * inputs.attention_mask.unsqueeze(-1)).sum(1)
        )
    print("embedding_seconds", time.perf_counter() - start)
    return z.reshape(-1, 3, z.shape[-1])


def evaluate(rows, outputs):
    vec = embedding(rows)

    scores = defaultdict(Counter)
    for j, r in enumerate(rows):
        atoms = [outputs[ATOM, x[:110]] for x in r["texts"]]

        def summary(idx):
            return outputs[SUMMARY, "\n".join(r["texts"][i][:50] for i in idx)]

        all_ids = (0, 1, 2)
        for query in (0, 1):
            for drop in (0, 1):
                keep = tuple(i for i in all_ids if i != drop)
                for private in (False, True):
                    team = all_ids if private else keep
                    idx = 0 if private else 2 - drop

                    def state(ids):
                        return frozenset(atoms[i] for i in ids)

                    decisions = dict(
                        raw=True,
                        embedding=float(vec[j, 0] @ vec[j, idx]) >= 0.9,
                        summary=summary(team) == summary(all_ids),
                        universal=state(team) == state(all_ids),
                        visibility=state(keep) == state(all_ids),
                        conditioned=any(atoms[i] == atoms[query] for i in keep),
                        binding=lookup(
                            [(r["actions"][i], r["texts"][i], atoms[i]) for i in keep],
                            r["actions"][query],
                            atoms[query],
                        )
                        == r["texts"][query],
                    )
                    for label, merge in decisions.items():
                        s = scores[label]
                        s["pairs"] += 1
                        s["merge"] += merge
                        s["false_merge"] += merge and query == drop
                        s["false_split"] += not merge and query != drop
    return scores


if __name__ == "__main__":
    results = infer(("dcc", "wide", "alf"))
    (DATA / "probe.json").write_text(json.dumps(results, indent=2) + "\n")
