"""Unit tests for scripts/bootstrap_self_references.py."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

from scripts.bootstrap_self_references import (
    BootstrapCheckpointStore,
    GateDecision,
    evaluate_candidate_gates,
    load_reference_bundle,
    run_self_bootstrap,
    select_consensus_references,
)
from slime_plugins.stackplanner import dcc_archive


def _grounded_episode(
    ep_id: str,
    *,
    dataset: str = "rulearena_nba",
    task_id: str = "nba-q1",
    score: float = 1.0,
    termination: str = "completed",
    extra_turns: int = 0,
    grounded: bool = True,
) -> dict:
    from test_sp_dcc_replay import _delegation_episode, _researcher_trace, _turn

    if not grounded:
        # Pure guess with no tool/file read receipt -> zero grounded facts & zero checks.
        return {
            "id": ep_id,
            "record_id": ep_id,
            "production_episode_id": ep_id,
            "context": [dataset, task_id],
            "policy": "Qwen3-30B-A3B",
            "posterior_reference": False,
            "terminal_score": score,
            "termination": termination,
            "final_answer": "Answer: False.",
            "sources": {},
            "trace": [
                {
                    "scope": "central",
                    "role": "central",
                    "kind": "model_request",
                    "decision_id": f"{ep_id}-guess",
                    "messages": [{"type": "human", "content": "Is this NBA trade compliant?"}],
                },
                {
                    "scope": "central",
                    "role": "central",
                    "kind": "model_response",
                    "decision_id": f"{ep_id}-guess",
                    "messages": [{"type": "ai", "content": "Answer: False."}],
                },
            ],
        }

    child = _researcher_trace()
    for i in range(extra_turns):
        child[3:3] = _turn(
            child[0]["scope"],
            f"extra-{i}",
            child[-1]["messages"],
            dict(type="ai", content=f'"Extra note {i} confirming CBA clause."'),
        )
    child[3:3] = _turn(
        child[0]["scope"],
        "explain",
        child[-1]["messages"],
        dict(type="ai", content='"The complete clause stays inside the specialist trace."'),
    )
    ep = _delegation_episode(specialist_trace=child)
    ep = dict(
        ep,
        id=ep_id,
        record_id=ep_id,
        production_episode_id=ep_id,
        context=[dataset, task_id],
        policy="Qwen3-30B-A3B",
        posterior_reference=False,
        terminal_score=score,
        termination=termination,
    )
    return ep


def test_three_quality_gates_reject_bad_and_accept_grounded():
    # Reject score != 1.0
    wrong = _grounded_episode("wrong", score=0.0)
    dec_wrong = evaluate_candidate_gates(wrong)
    assert not dec_wrong.passed
    assert "strict_score_not_one" in dec_wrong.reasons

    # Reject loop_capped / unfinished
    capped = _grounded_episode("capped", score=1.0, termination="loop_capped")
    dec_capped = evaluate_candidate_gates(capped)
    assert not dec_capped.passed
    assert any(r.startswith("unclean_termination:") for r in dec_capped.reasons)

    # Reject zero-evidence lucky guess even when score == 1.0 and termination == completed
    guess = _grounded_episode("guess", score=1.0, termination="completed", grounded=False)
    dec_guess = evaluate_candidate_gates(guess)
    assert not dec_guess.passed
    assert "empty_grounded_evidence" in dec_guess.reasons or "empty_checks" in dec_guess.reasons

    # Accept genuine grounded multi-role episode
    good = _grounded_episode("good", score=1.0, termination="completed", grounded=True)
    dec_good = evaluate_candidate_gates(good)
    assert dec_good.passed
    assert dec_good.grounded_fact_count >= 1
    assert dec_good.check_count >= 1


def test_consensus_selection_prefers_corroborated_and_concise_top_k():
    # Two concise paths share consensus check "evidence:c1"; one verbose outlier only has "evidence:c9".
    cands = [
        ({"id": "concise-1"}, GateDecision(True, (), 3, 2, 1, 4, ("evidence:c1", "verification:v1"))),
        ({"id": "concise-2"}, GateDecision(True, (), 3, 2, 1, 5, ("evidence:c1", "verification:v1"))),
        ({"id": "bloated-3"}, GateDecision(True, (), 3, 2, 1, 14, ("evidence:c1", "verification:v1"))),
        ({"id": "outlier-4"}, GateDecision(True, (), 1, 1, 0, 2, ("evidence:c9",))),
    ]
    selected = select_consensus_references(cands, max_per_question=3)
    ids = [ep["id"] for ep, _ in selected]
    assert len(ids) == 3
    assert ids[0] == "concise-1"
    assert ids[1] == "concise-2"
    assert "outlier-4" not in ids


def test_resumable_two_pass_bootstrap_and_bundle_compatibility(tmp_path: Path):
    tasks = [
        {"id": "nba-easy", "dataset": "rulearena_nba", "complexity": 0},
        {"id": "nba-hard", "dataset": "rulearena_nba", "complexity": 2},
        {"id": "finre-rev", "dataset": "finauditing_finre", "error_class": "Reversal"},
    ]
    calls: list[tuple[str, int, int]] = []

    async def fake_sampler(task, pass_index, attempt_index):
        q_id = task["id"]
        calls.append((q_id, pass_index, attempt_index))
        ep_id = f"{q_id}-p{pass_index}-a{attempt_index}"
        if q_id == "nba-easy":
            # Pass 1 produces 2 passing grounded episodes -> Pass 2 MUST NOT run.
            return _grounded_episode(ep_id, dataset=task["dataset"], task_id=q_id, score=1.0, extra_turns=attempt_index)
        if q_id == "nba-hard":
            # Pass 1 fails (score=0 or lucky zero-evidence guess); Pass 2 rescues on attempt 1!
            if pass_index == 1:
                if attempt_index == 0:
                    return _grounded_episode(ep_id, dataset=task["dataset"], task_id=q_id, score=0.0)
                return _grounded_episode(ep_id, dataset=task["dataset"], task_id=q_id, score=1.0, grounded=False)
            return _grounded_episode(ep_id, dataset=task["dataset"], task_id=q_id, score=1.0 if attempt_index == 1 else 0.0)
        # finre-rev stays uncovered across both passes.
        return _grounded_episode(ep_id, dataset=task["dataset"], task_id=q_id, score=0.0)

    ckpt = tmp_path / "attempts_r0.jsonl"
    out_dir = tmp_path / "bundle_r0"

    res = asyncio.run(
        run_self_bootstrap(
            tasks,
            fake_sampler,
            checkpoint_path=ckpt,
            output_dir=out_dir,
            round_index=0,
            first_pass_rollouts=2,
            second_pass_rollouts=2,
            max_per_question=3,
            model_name="Qwen3-30B-A3B",
            concurrency=2,
        )
    )

    # Pass 2 was triggered ONLY for nba-hard and finre-rev, NOT nba-easy.
    pass2_qs = {q for q, p, _ in calls if p == 2}
    assert pass2_qs == {"nba-hard", "finre-rev"}

    audit = res["audit"]
    assert audit["overall"]["total_questions"] == 3
    assert audit["overall"]["covered_questions"] == 2
    assert audit["overall"]["second_pass_triggered"] == 2
    assert audit["overall"]["second_pass_rescued"] == 1
    assert "rulearena_nba:complexity_0" in audit["by_stratum"]
    assert "rulearena_nba:complexity_2" in audit["by_stratum"]
    assert "finauditing_finre:Reversal" in audit["by_stratum"]

    # Verify bundle files, tar.zst round-trip, SHA256 checksums, and dcc_archive compatibility!
    bundle = res["bundle"]
    archive_path = Path(bundle["archive_path"])
    refs_json_path = Path(bundle["references_json_path"])
    sha_path = Path(bundle["sha256_path"])
    assert archive_path.is_file()
    assert refs_json_path.is_file()
    assert sha_path.is_file()

    # Check SHA256 matches actual file bytes.
    sha_text = sha_path.read_text(encoding="utf-8")
    expected_digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert f"{expected_digest}  {archive_path.name}" in sha_text

    # Round-trip load from .tar.zst!
    loaded = load_reference_bundle(archive_path)
    assert len(loaded) == bundle["selected_count"] == 3
    assert all(r["posterior_reference"] is True and r["model_tier"] == "strong" for r in loaded)

    # Verify dcc_archive._exported reads the exported references.json cleanly!
    examples = {("rulearena_nba", "nba-easy"): object(), ("rulearena_nba", "nba-hard"): object()}
    archived = list(dcc_archive._exported(refs_json_path, examples, reference_only=True))
    assert len(archived) == 3

    # Re-running against the same checkpoint must be 100% resumable (0 new sampler calls)!
    calls_before = len(calls)
    res_resume = asyncio.run(
        run_self_bootstrap(
            tasks,
            fake_sampler,
            checkpoint_path=ckpt,
            output_dir=out_dir,
            round_index=0,
            first_pass_rollouts=2,
            second_pass_rollouts=2,
            max_per_question=3,
            model_name="Qwen3-30B-A3B",
            concurrency=2,
        )
    )
    assert len(calls) == calls_before
    assert res_resume["bundle"]["selected_count"] == 3

    # Verify Round 1 merge with Round 0 prior_references preserves existing references in filter_only mode!
    res_r1 = asyncio.run(
        run_self_bootstrap(
            tasks,
            sampler=None,
            checkpoint_path=tmp_path / "attempts_r1.jsonl",
            output_dir=tmp_path / "bundle_r1",
            round_index=1,
            prior_references=loaded,
            max_per_question=3,
            filter_only=True,
        )
    )
    assert res_r1["audit"]["overall"]["covered_questions"] == 2
    assert Path(res_r1["bundle"]["archive_path"]).name == "strong_refs_self_r1.tar.zst"
