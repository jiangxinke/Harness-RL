import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("dcc_audit", Path(__file__).with_name("audit.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_stopped_training_is_reported_even_when_supervisor_keeps_polling():
    result = module.audit({"updated_at": 2000, "jobs": {
        "clause": {"phase": "failed", "status": {"completed_updates": 39}},
    }}, 2001)
    assert result["jobs"]["clause"]["updates"] == 39
    assert result["issues"] == [{"job": "clause", "severity": "error", "reason": "failed"}]
    assert not result["all_jobs_complete"]


def test_stale_running_progress_and_nonfinite_metrics_are_visible():
    result = module.audit({"updated_at": 4000, "jobs": {
        "clause": {"phase": "running", "alive": True, "checked_at": 4000,
                   "status": {"updated_at": 2000, "metrics": {"loss": float("nan"), "zero_reward_rate": 1}}},
    }}, 4001)
    assert {i["reason"] for i in result["issues"]} == {
        "nonfinite_metric", "no_progress_for_30_minutes", "all_zero_reward",
    }
    json.dumps(result, allow_nan=False)


def test_completed_jobs_do_not_require_new_health_checks():
    result = module.audit({"updated_at": 4000, "jobs": {
        "nba": {"phase": "complete", "checked_at": 1, "alive": False,
                "status": {"updated_at": 1, "completed_updates": 50}},
    }}, 4001)
    assert result["all_jobs_complete"]
    assert not result["issues"]


def test_mixed_evaluation_reports_unscored_and_empty_deliveries():
    result = {"jobs": {"validation": {}}, "issues": []}
    summary = {
        name: {"questions": 21, "scored": 21, "empty_text": 0, "accuracy": .5}
        for name in ("nba", "clause", "finre")
    }
    summary["finre"].update(scored=20, empty_text=1)
    module.attach_mixed_evaluation(result, "validation", summary)
    assert result["jobs"]["validation"]["evaluation"]["nba"]["accuracy"] == .5
    assert result["issues"] == [{
        "job": "validation", "dataset": "finre", "severity": "error",
        "reason": "mixed_evaluation_has_failures",
    }]


def test_prelaunch_probe_does_not_report_new_worker_as_dead():
    result = module.audit({"updated_at": 4000, "jobs": {
        "base": {"phase": "running", "alive": False, "checked_at": 3998,
                 "launched": 3999, "status": {}},
    }}, 4001)
    assert not result["issues"]
