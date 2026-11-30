"""A workflow improvement must not hide a changed model or evaluation protocol."""

import pytest

from experiments.dcc_clause_repair_20261119 import workflow_trial


def manifest():
    return {"execution_guidance_sha256": "original", "context_tokens": 73728,
            "harness_revision": "fixed-native", "clause_quote_review": True,
            "frozen_model": "fixed-frozen", "central_adapter": "published-step005"}


def test_workflow_ablation_allows_only_the_recorded_guidance_change():
    original = manifest()
    candidate = {**original, "execution_guidance_sha256": "scope-check"}
    workflow_trial.compare_manifests(original, candidate)
    assert original == manifest()


@pytest.mark.parametrize("change", [
    {"context_tokens": 65536}, {"harness_revision": "changed-native"},
    {"clause_source_ready_no_reread": True}, {"clause_compact_reporter": True},
    {"clause_quote_review": False}, {"frozen_model": "changed-frozen"},
    {"clause_syntax_grammar_backend": "sglang"},
])
def test_other_interventions_cannot_be_attributed_to_the_workflow(change):
    with pytest.raises(ValueError, match="also changed"):
        workflow_trial.compare_manifests(manifest(), {**manifest(), "execution_guidance_sha256": "new", **change})


def test_no_intervention_and_an_unbound_policy_are_rejected():
    with pytest.raises(ValueError, match="did not change"):
        workflow_trial.compare_manifests(manifest(), manifest())
    with pytest.raises(ValueError, match="fixed recorded policy"):
        workflow_trial.compare_manifests(manifest(), {**manifest(), "central_adapter": None, "execution_guidance_sha256": "new"})


def test_quote_switch_is_an_independent_ablation():
    original = manifest()
    candidate = {**original, "clause_quote_review": False}
    workflow_trial.compare_manifests(original, candidate, "clause_quote_review")
    with pytest.raises(ValueError, match="also changed"):
        workflow_trial.compare_manifests(original, {**candidate, "execution_guidance_sha256": "new"}, "clause_quote_review")
    with pytest.raises(ValueError, match="unsupported"):
        workflow_trial.compare_manifests(original, candidate, "unrecorded_key")


def test_native_harness_ablation_keeps_guidance_policy_and_quote_flag_fixed():
    original = manifest()
    candidate = {**original, "harness_revision": "fixed-literal-evidence"}
    workflow_trial.compare_manifests(original, candidate, "harness_revision")
    for change in ({"execution_guidance_sha256": "new"}, {"clause_quote_review": False}):
        with pytest.raises(ValueError, match="also changed"):
            workflow_trial.compare_manifests(original, {**candidate, **change}, "harness_revision")
    with pytest.raises(ValueError, match="both recorded revisions"):
        workflow_trial.compare_manifests(original, {**candidate, "harness_revision": None}, "harness_revision")


def test_guidance_delivery_changes_require_a_new_baseline():
    original = {**manifest(), "guidance_delivery": "legacy-prelude-v1"}
    fixed = {**original, "guidance_delivery": "latest-user-inline-v1", "execution_guidance_sha256": "new"}
    with pytest.raises(ValueError, match="also changed guidance_delivery"):
        workflow_trial.compare_manifests(original, fixed)


def test_semantic_switch_requires_matching_guidance_and_native_source():
    original = {**manifest(), "clause_semantic_review": False}
    changed = {**original, "clause_semantic_review": True}
    workflow_trial.compare_manifests(original, changed, "clause_semantic_review")
    with pytest.raises(ValueError, match="also changed"):
        workflow_trial.compare_manifests(original, {**changed, "harness_revision": "new"}, "clause_semantic_review")


def test_syntax_grammar_cannot_be_hidden_in_a_guidance_trial():
    original = {**manifest(), "clause_syntax_grammar": False}
    changed = {**original, "clause_syntax_grammar": True}
    with pytest.raises(ValueError, match="also changed clause_syntax_grammar"):
        workflow_trial.compare_manifests(original, {**changed, "execution_guidance_sha256": "new"})
    workflow_trial.compare_manifests(original, changed, "clause_syntax_grammar")
    with pytest.raises(ValueError, match="also changed"):
        workflow_trial.compare_manifests(original, {**changed, "harness_revision": "new"}, "clause_syntax_grammar")
