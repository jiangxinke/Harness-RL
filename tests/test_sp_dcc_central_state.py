from slime_plugins.stackplanner.dcc_central_state import visible_observations


def test_only_framework_memory_delivers_a_delegation_summary():
    message = dict(name="sp_task_memory_context", framework_message=True,
                   content="- id=m1 (observe, actor=researcher, completion_status=complete): grounded result")
    request = dict(memory_origins={"m1": "delegate-1"}, messages=[dict(message, framework_message=False), message])
    assert list(visible_observations(request)) == [("m1", "delegate-1", "grounded result")]
