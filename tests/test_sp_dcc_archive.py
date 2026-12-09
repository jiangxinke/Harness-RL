import hashlib
import json
from types import SimpleNamespace

import pytest

from slime_plugins.stackplanner.dcc_archive import load_rollouts
from slime_plugins.stackplanner.dcc_graph import build_graph
from slime_plugins.stackplanner.dcc_replay import replay_group


def test_historical_test_episodes_need_no_sampling_or_progress_metadata(tmp_path):
    context = ("finauditing_finre", "historical")
    task = "Determine the relationship between ExampleAxis and ExampleMember."
    episodes = []
    for identity, reference, answer in (("strong", True, "First conclusion"), ("weak", False, "Second conclusion")):
        request = dict(type="human", content=task)
        response = dict(type="ai", content=answer)
        episodes.append(dict(
            id=identity, context=context, policy=identity, posterior_reference=reference,
            model_tier="strong" if reference else "weak", terminal_score=float(reference),
            task_text=task, final_answer=answer, termination="completed", sources={},
            trace=[
                dict(kind="model_request", role="central", scope="central", decision_id="answer",
                     visibility_estimated=True, messages=[request]),
                dict(kind="model_response", role="central", scope="central", decision_id="answer",
                     messages=[response]),
                dict(kind="scope_end", role="central", scope="central", messages=[request, response]),
            ]))
    path = tmp_path / "raw-episodes.json"
    path.write_text(json.dumps(episodes))
    imported = load_rollouts([path], {context: object()})
    assert [episode["posterior_reference"] for episode in imported] == [True, False]
    lanes, checks = replay_group(imported)
    graph = build_graph(lanes, checks, score=True)
    assert checks == ()
    assert len(graph["edges"]) == 2
    assert graph["episode_scores"] == {"strong": 1.0, "weak": 0.0}
    assert {member["state"]["phase"] for member in graph["occurrences"]} == {"ongoing", "delivered"}
    assert all(edge["sampled"] is None for edge in graph["edges"])
    assert not graph["comparison_groups"]
    assert graph["statistics"]["observations"] == 4


def test_history_selection_preserves_episode_identity(tmp_path):
    context = ("finauditing_finre", "history")
    rows = [dict(id=name, context=context, terminal_score=None, trace=[]) for name in ("one", "two")]
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(rows))
    selected = load_rollouts([path], {context: object()}, episode_ids=["two"])
    assert [row["id"] for row in selected] == ["two"]
    assert selected[0]["posterior_reference"] is False
    with pytest.raises(ValueError, match="absent"):
        load_rollouts([path], {context: object()}, episode_ids=["missing"])


def test_benchmark_archive_can_contain_multiple_rollouts_of_one_task(tmp_path):
    from slime_plugins.stackplanner import dcc_archive

    root = tmp_path / "run"
    (root / "inference").mkdir(parents=True)
    (root / "evaluation-accuracy").mkdir()
    predictions = [dict(task_id="task", episode_id=name, split="test", delivery="",
                        status="completed", input_sha256="input") for name in ("one", "two")]
    (root / "inference/predictions.jsonl").write_text("\n".join(map(json.dumps, predictions)))
    (root / "evaluation-accuracy/scores.jsonl").write_text("")
    example = SimpleNamespace(
        public_row=dict(split="test", question="Review the materials."),
        context=("finauditing_finre", "task"), prompt="Review the materials.",
        manifest=lambda **fields: dict(fields, context=("finauditing_finre", "task"),
                                      model_tier="strong" if fields["posterior_reference"] else "weak"),
    )
    rows = load_rollouts([root], {example.context: example})
    assert [row["id"] for row in rows] == ["one", "two"]
    assert all(row["posterior_reference"] is False for row in rows)
    assert all("archived_model_trace_unavailable" in row["missing"] for row in rows)
    references = load_rollouts([root], {example.context: example}, reference_inputs=[root])
    assert all(row["posterior_reference"] is True for row in references)


def test_single_episode_export_is_a_raw_rollout(tmp_path):
    context = ("finauditing_finre", "single")
    path = tmp_path / "episode.json"
    path.write_text(json.dumps(dict(id="episode", context=context, terminal_score=1, trace=[],
                                    posterior_reference=True, model_tier="strong")))
    assert load_rollouts([path], {context: object()})[0]["id"] == "episode"
    from slime_plugins.stackplanner.dcc_archive import load_references
    assert load_references([path], {context: object()})[0]["posterior_reference"] is True


def test_nba_archive_finds_native_wrapped_user_message(tmp_path, monkeypatch):
    from slime_plugins.stackplanner import dcc_archive

    task = "rulearena-nba-comp0-000"
    material = {"documents": [], "rules": []}
    episode = SimpleNamespace(
        public_row=material, bundle=tmp_path, base_prompt_sha256="prompt-sha", sources={}
    )
    monkeypatch.setattr(
        dcc_archive, "_bundle_inputs", lambda _: {task: ("input-sha", "prompt-sha")}
    )
    path = tmp_path / "attempts/0000/model-events.jsonl"
    path.parent.mkdir(parents=True)
    prompt = "--- BEGIN USER INPUT ---\nReview the NBA scenario.\n--- END USER INPUT ---"
    messages = [
        dict(type="system", id="input-thread", content="Dynamic context"),
        dict(type="human", id="input-thread__user", name="user-input", content=prompt),
    ]
    events = [
        dict(kind="model_request", scope="central", decision_id="decision", messages=messages),
        dict(kind="provider_request", decision_id="decision",
             request={"messages": [{"role": "user", "content": prompt}]}),
    ]
    path.write_text("".join(
        json.dumps(dict(event, event_index=index, episode_id="episode")) + "\n"
        for index, event in enumerate(events)
    ))
    prediction = dict(
        task_id=task, materials=material, input_sha256="input-sha", attempt="0000",
        trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        episode_id="episode", thread_id="thread",
    )
    missing = []
    archived_prompt, _, _, _ = dcc_archive._native_episode(tmp_path, prediction, episode, missing)
    assert archived_prompt == prompt
    assert missing == []
