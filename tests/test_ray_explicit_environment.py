"""CPU coverage of explicit runtime environment inheritance through native actors."""

import pytest

from slime.ray import utils

SELECTOR = "SLIME_RAY_INHERITED_ENV_VARS"


@pytest.fixture
def environment(monkeypatch):
    values = {}
    monkeypatch.setattr(utils.os, "environ", values)
    return values


@pytest.mark.parametrize("selector", [None, ""])
def test_unset_selector_inherits_runtime_paths_and_metrics_without_harness_settings(environment, selector):
    environment.update(
        PATH="/runtime/bin",
        PYTHONPATH="/runtime/python",
        DEER_FLOW_CONFIG_PATH="/runtime/config.yaml",
        SP_TRAINING_RUN_ID="existing-run",
        SP_PRIVATE_TOKEN="driver-only",
        SLIME_METRICS_JSONL="metrics.jsonl",
        SLIME_RUN_ID="native-run",
        PROJECT_ROOT="/unselected/project",
        UNRELATED_SECRET="must-not-propagate",
    )
    if selector is not None:
        environment[SELECTOR] = selector

    assert utils.add_default_ray_env_vars() == utils.RAY_DEFAULT_ENV_VARS | {
        "PATH": "/runtime/bin",
        "PYTHONPATH": "/runtime/python",
        "SLIME_METRICS_JSONL": "metrics.jsonl",
        "SLIME_RUN_ID": "native-run",
    }


def test_explicit_names_preserve_values_without_forwarding_other_environment(environment, capsys, caplog):
    environment.update(
        {
            SELECTOR: " HARNESS_HOME, PROJECT_ROOT,TMPDIR,_cache2,HARNESS_HOME ",
            "HARNESS_HOME": "/runtime/harness with spaces",
            "PROJECT_ROOT": "/runtime/project",
            "TMPDIR": "/runtime/tmp",
            "_cache2": "$LITERAL/not-expanded",
            "UNSELECTED_TOKEN": "must-not-propagate",
        }
    )

    assert utils.add_default_ray_env_vars() == utils.RAY_DEFAULT_ENV_VARS | {
        name: environment[name] for name in (SELECTOR, "HARNESS_HOME", "PROJECT_ROOT", "TMPDIR", "_cache2")
    }
    assert capsys.readouterr() == ("", "")
    assert not caplog.records


def test_missing_and_empty_selected_values_are_omitted(environment):
    environment.update({SELECTOR: "MISSING,EMPTY,PRESENT,RAY_USE_UVLOOP", "EMPTY": "", "PRESENT": "0"})

    assert utils.add_default_ray_env_vars() == utils.RAY_DEFAULT_ENV_VARS | {
        SELECTOR: environment[SELECTOR],
        "PRESENT": "0",
    }


def test_explicit_env_vars_override_defaults_inherited_values_and_empty_values(environment):
    environment.update(
        {
            SELECTOR: "HARNESS_HOME,TMPDIR,RAY_USE_UVLOOP",
            "HARNESS_HOME": "/driver/harness",
            "TMPDIR": "/driver/tmp",
            "RAY_USE_UVLOOP": "inherited",
            "PYTHONPATH": "/driver/python",
        }
    )
    overrides = {"HARNESS_HOME": "/actor/harness", "TMPDIR": "", "RAY_USE_UVLOOP": "explicit", "PYTHONPATH": ""}
    original = overrides.copy()

    result = utils.add_default_ray_env_vars(overrides)

    assert result == utils.RAY_DEFAULT_ENV_VARS | {SELECTOR: environment[SELECTOR]} | overrides
    assert overrides == original


def test_selector_and_explicit_values_survive_nested_actor_environment(environment):
    environment.update(
        {
            SELECTOR: "HARNESS_HOME,PROJECT_ROOT,TMPDIR",
            "HARNESS_HOME": "/driver/harness",
            "PROJECT_ROOT": "/driver/project",
            "TMPDIR": "/driver/tmp",
            "UNSELECTED_TOKEN": "must-not-propagate",
        }
    )
    parent = utils.add_default_ray_env_vars({"HARNESS_HOME": "/parent/harness"})
    environment.clear()
    environment.update(parent)
    environment["NODE_ONLY_TOKEN"] = "must-not-propagate"

    child = utils.add_default_ray_env_vars({"TMPDIR": "/child/tmp"})

    assert child == parent | {"TMPDIR": "/child/tmp"}
    environment.clear()
    environment.update(child)
    assert utils.add_default_ray_env_vars() == child


@pytest.mark.parametrize("selector", ["TMPDIR", ""])
def test_explicit_selector_overrides_process_selector(environment, selector):
    environment.update({SELECTOR: "HARNESS_HOME", "HARNESS_HOME": "/driver/harness", "TMPDIR": "/driver/tmp"})

    result = utils.add_default_ray_env_vars({SELECTOR: selector})

    expected = utils.RAY_DEFAULT_ENV_VARS | {SELECTOR: selector}
    if selector:
        expected["TMPDIR"] = "/driver/tmp"
    assert result == expected


@pytest.mark.parametrize(
    "selector",
    [
        "9INVALID",
        "HAS-DASH",
        "HAS.DOT",
        "NAME=value",
        "NAME OTHER",
        "NAME\nOTHER",
        "$NAME",
        "*",
        "NAME;OTHER",
        "变量",
        "NAME,,OTHER",
        ",NAME",
        "NAME,",
        " ",
    ],
)
@pytest.mark.parametrize("explicit_selector", [False, True])
def test_invalid_names_fail_without_dumping_values(environment, selector, explicit_selector):
    environment.update({SELECTOR: selector, "PRIVATE_TOKEN": "must-not-appear"})
    overrides = None
    if explicit_selector:
        environment[SELECTOR] = "PRIVATE_TOKEN"
        overrides = {SELECTOR: selector}

    with pytest.raises(ValueError, match=SELECTOR) as error:
        utils.add_default_ray_env_vars(overrides)

    assert "must-not-appear" not in str(error.value)
