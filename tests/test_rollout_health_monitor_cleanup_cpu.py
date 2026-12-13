"""CPU regressions for bounded health-monitor stop and late check completion."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

NUM_GPUS = 0


@pytest.fixture
def monitor_case(monkeypatch):
    ray = ModuleType("ray")
    monkeypatch.setitem(sys.modules, "ray", ray)
    path = Path(__file__).resolve().parents[1] / "slime/slime/utils/health_monitor.py"
    spec = importlib.util.spec_from_file_location("health_monitor_cleanup_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    thread_errors = []
    monkeypatch.setattr(threading, "excepthook", lambda args: thread_errors.append(args.exc_value))
    cases = []

    def make(*, failure=False, engines=True):
        entered, release, killed = (threading.Event() for _ in range(3))
        reference, shutdown_reference = object(), object()
        actions, joins = [], []

        def get(ref):
            if ref is shutdown_reference:
                return None
            assert ref is reference
            entered.set()
            assert release.wait(2), "finite synthetic health check was not released"
            if failure:
                raise RuntimeError("synthetic health failure")
            return None

        def shutdown():
            actions.append("shutdown")
            return shutdown_reference

        def kill(engine):
            actions.append("kill")
            killed.set()

        ray.get, ray.kill = get, kill
        engine = SimpleNamespace(health_generate=SimpleNamespace(remote=lambda **_: reference), shutdown=SimpleNamespace(remote=shutdown))
        group = SimpleNamespace(all_engines=[engine] if engines else [], engines=[engine] if engines else [], nodes_per_engine=1)
        args = SimpleNamespace(rollout_health_check_interval=0.01, rollout_health_check_timeout=0.01, rollout_health_check_first_wait=0)
        monitor = module.RolloutHealthMonitor(group, args)
        case = SimpleNamespace(monitor=monitor, group=group, engine=engine, entered=entered, release=release,
                               killed=killed, actions=actions, joins=joins, owned=[])

        def start():
            assert monitor.start()
            thread = monitor._thread
            if thread not in case.owned:
                case.owned.append(thread)
            monitor.resume()
            assert entered.wait(1)
            return thread

        def shorten_join(thread):
            original = thread.join

            def bounded_join(timeout=None):
                joins.append(timeout)
                # Exercise the real join/is_alive branch quickly. The separate
                # process proof retains the production join budget unchanged.
                original(timeout=min(timeout, 0.02) if timeout is not None else timeout)

            monkeypatch.setattr(thread, "join", bounded_join)
            return original

        case.start, case.shorten_join = start, shorten_join
        cases.append(case)
        return case

    yield make, thread_errors
    for case in cases:
        case.release.set()
        if case.monitor._thread is not None and case.monitor._thread not in case.owned:
            case.owned.append(case.monitor._thread)
        # Stop any restarted monitor without waiting for the synthetic RPC.
        if case.monitor._stop_event is not None:
            case.monitor._stop_event.set()
        for thread in case.owned:
            threading.Thread.join(thread, timeout=2)
            assert not thread.is_alive()


def test_short_health_check_stops_and_clears_state(monitor_case):
    make, errors = monitor_case
    case = make()
    thread = case.start()
    case.release.set()
    case.monitor.stop()
    assert not thread.is_alive()
    assert case.monitor._thread is case.monitor._stop_event is case.monitor._pause_event is None
    assert not case.monitor.is_checking_enabled()
    assert not errors


def test_stop_timeout_retains_live_handle_and_events(monitor_case):
    make, errors = monitor_case
    case = make()
    thread = case.start()
    original_join = case.shorten_join(thread)
    stop_event, pause_event = case.monitor._stop_event, case.monitor._pause_event
    case.monitor.stop()
    assert case.joins == [5.02]
    assert thread.is_alive()
    assert case.monitor._thread is thread
    assert case.monitor._stop_event is stop_event and stop_event.is_set()
    assert case.monitor._pause_event is pause_event
    assert not case.monitor.is_checking_enabled()
    case.release.set()
    original_join(1)
    assert not thread.is_alive() and not errors


def test_start_does_not_replace_a_stopping_live_thread(monitor_case):
    make, errors = monitor_case
    case = make()
    thread = case.start()
    original_join = case.shorten_join(thread)
    case.monitor.stop()
    assert case.monitor.start()
    assert case.monitor._thread is thread
    assert thread.is_alive()
    case.release.set()
    original_join(1)
    assert not errors


def test_resume_cannot_reenable_a_stopping_monitor(monitor_case):
    make, errors = monitor_case
    case = make()
    thread = case.start()
    original_join = case.shorten_join(thread)
    case.monitor.stop()
    case.monitor.resume()
    assert not case.monitor.is_checking_enabled()
    case.release.set()
    original_join(1)
    assert not thread.is_alive() and not errors


def test_dead_stopping_thread_can_restart(monitor_case):
    make, errors = monitor_case
    case = make()
    thread = case.start()
    original_join = case.shorten_join(thread)
    case.monitor.stop()
    case.release.set()
    original_join(1)
    assert not thread.is_alive()
    assert case.monitor.start()
    replacement = case.monitor._thread
    case.owned.append(replacement)
    assert replacement is not thread and replacement.is_alive()
    assert not case.monitor._stop_event.is_set()
    case.monitor.stop()
    assert not replacement.is_alive() and not errors


def test_failure_returning_after_stop_does_not_shutdown_or_kill(monitor_case):
    make, errors = monitor_case
    case = make(failure=True)
    thread = case.start()
    original_join = case.shorten_join(thread)
    case.monitor.stop()
    case.release.set()
    original_join(1)
    assert not thread.is_alive()
    assert case.actions == []
    assert case.group.all_engines == [case.engine]
    assert not errors


def test_active_health_failure_still_shuts_down_and_kills(monitor_case):
    make, errors = monitor_case
    case = make(failure=True)
    case.start()
    case.release.set()
    assert case.killed.wait(1)
    case.monitor.stop()
    assert case.actions == ["shutdown", "kill"]
    assert case.group.all_engines == [None]
    assert not errors


def test_pause_keeps_existing_inflight_health_failure_policy(monitor_case):
    make, errors = monitor_case
    case = make(failure=True)
    case.start()
    case.monitor.pause()
    assert not case.monitor.is_checking_enabled()
    case.release.set()
    assert case.killed.wait(1)
    case.monitor.stop()
    assert case.actions == ["shutdown", "kill"]
    assert case.group.all_engines == [None]
    assert not errors


def test_no_engine_start_remains_a_noop(monitor_case):
    make, errors = monitor_case
    case = make(engines=False)
    assert case.monitor.start() is False
    case.monitor.stop()
    assert case.monitor._thread is None and not errors
