"""What a bot's turn leaves running reports back as that bot's, never as the person's turn.

A process and a delegation outlive the turn that started them; their result opens a turn of its own. The memory
author guard reads that turn's author, so the bot is stamped at the start and rides every notice, a restart, a
managed worker's ledger and the subagent itself. A person's work carries no stamp and behaves as upstream's.
"""

from __future__ import annotations

import contextlib
import queue
import threading
from types import SimpleNamespace

import pytest

from agent.turn_author import bound_turn_author, current_turn_author

BOT = {"id": "bot:peer", "name": "Peer", "is_bot": True}
ANN = {"id": "u1", "name": "Ann", "is_bot": False}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from terminal_backends.process_registry import ProcessRegistry
    made = ProcessRegistry()
    yield made
    made.kill_all()


@pytest.mark.parametrize("author, expected", [(BOT, BOT), (ANN, None), (None, None)])
def test_every_process_notice_carries_the_bot_that_spawned_it(registry, tmp_path, author, expected):
    with bound_turn_author(author):
        session = registry.spawn_local(command="echo done", cwd=str(tmp_path), task_id="t")
    registry.arm_completion_notice(session)
    completion = registry.completion_queue.get(timeout=20)
    assert completion["type"] == "completion" and completion.get("turn_author") == expected
    assert registry._watch_event_base(session).get("turn_author") == expected  # watch matches and heartbeats

    from gateway.run_notifications import GatewayNotificationsMixin
    built = GatewayNotificationsMixin._build_process_completion_event({"session_key": "k"}, session, session.id)
    assert built.get("turn_author") == expected


def test_a_recovered_process_still_reports_as_the_bot(registry, tmp_path):
    from terminal_backends.process_registry import ProcessRegistry
    with bound_turn_author(BOT):
        session = registry.spawn_local(command="sleep 60", cwd=str(tmp_path), task_id="t")
    registry._write_checkpoint()
    after_restart = ProcessRegistry()
    assert after_restart.recover_from_checkpoint() == 1
    assert after_restart.get(session.id).turn_author == BOT


def test_a_delegations_result_carries_the_dispatching_bot(monkeypatch):
    from agent.subagents import background
    with bound_turn_author(BOT):
        origin = background._capture_routing_origin()
    assert origin["turn_author"] == BOT
    with bound_turn_author(ANN):
        assert "turn_author" not in background._capture_routing_origin()

    record = {"delegation_id": "d1", "goal": "g", "dispatched_at": 1.0, **origin}
    assert background._dispatch_task(dict(record))["turn_author"] == BOT  # the durable row a restart replays
    event, _result, _silent = background.completion_event(record, {"summary": "ok"}, "completed")
    assert event["turn_author"] == BOT
    assert background.redact_completion_event(event)["turn_author"] == BOT


def test_a_managed_worker_may_record_a_bots_delegation(monkeypatch):
    """A Kanban worker's turns are a bot's; its ledger refuses routing keys, and must not refuse the author."""
    from agent.subagents.worker_ledger import WorkerDelegationLedger
    from persistence.authority.coordination import DELEGATION_EVENT_KEYS, DELEGATION_TASK_KEYS
    sent = []
    store = SimpleNamespace(scope={"session_id": "s"}, _apply=lambda op, payload: sent.append(payload) or {"value": None})
    record = {"delegation_id": "d1", "session_key": "", "parent_session_id": "s", "origin_ui_session_id": "",
              "origin_session_id": "", "goal": "g", "dispatched_at": 1.0, "turn_author": BOT}
    WorkerDelegationLedger(store).dispatch(record)
    assert sent[0]["task"]["turn_author"] == BOT
    assert "turn_author" in DELEGATION_TASK_KEYS and "turn_author" in DELEGATION_EVENT_KEYS


def test_a_bots_child_runs_as_the_bot_and_cannot_write_skills():
    from agent.subagents.child_run import _child_author
    from tools.skill_manager_tool import skill_manage
    assert _child_author(SimpleNamespace(_delegate_turn_author=None)) == {} == _child_author(SimpleNamespace())
    kwargs = _child_author(SimpleNamespace(_delegate_turn_author=BOT))
    with bound_turn_author(kwargs["turn_author"]):
        assert "came from a bot" in skill_manage(action="create", name="x", content="y")


def test_an_automatic_resume_builds_the_child_as_the_bot(monkeypatch):
    from agent.subagents import auto_resume
    monkeypatch.setattr(auto_resume, "_claim", lambda record, parent: ({**record, "auto_last_at": 1.0}, None))
    monkeypatch.setattr(auto_resume, "resume_message", lambda claimed: "go on")
    seen = []
    start = lambda claimed, unit, message: seen.append(current_turn_author())
    for task in ({"turn_author": BOT}, {}):
        assert auto_resume._resume({"subagent_id": "sa-1"}, {"parent_session_id": "s", "task": task}, start) == "resumed"
    assert seen == [BOT, None]


def test_the_gateway_never_batches_two_authors():
    from gateway.run_notifications import GatewayNotificationsMixin as G
    bot, person = {"session_key": "k", "turn_author": BOT}, {"session_key": "k"}
    for fields in (G._COMPLETION_BATCH_KEY_FIELDS, G._ASYNC_GROUP_KEY_FIELDS):
        assert G._event_route_key(bot, fields) != G._event_route_key(person, fields)
        assert G._event_route_key(bot, fields) == G._event_route_key(dict(bot), fields)


@pytest.mark.parametrize("flooder, expected", [(BOT, BOT), (None, None)])
def test_the_flood_summary_is_the_bots_when_a_bots_process_took_part(registry, flooder, expected):
    from terminal_backends import process_registry as pr
    while registry._global_watch_admit(1000.0, flooder):
        pass
    tripped = registry.completion_queue.get_nowait()
    assert tripped["type"] == "watch_overflow_tripped" and tripped.get("turn_author") == expected
    after = 1001.0 + pr.WATCH_GLOBAL_COOLDOWN_SECONDS
    assert registry._global_watch_admit(after)  # a person's match ends the cooldown
    released = registry.completion_queue.get_nowait()
    assert released["type"] == "watch_overflow_released" and released.get("turn_author") == expected
    while registry._global_watch_admit(after):
        pass
    assert "turn_author" not in registry.completion_queue.get_nowait()  # the next flood is the person's own


# -- The app's poller ---------------------------------------------------------------------------------------


@pytest.fixture
def surface(monkeypatch, tmp_path):
    from tui_gateway import server
    submits: list = []
    monkeypatch.setattr("agent.subagents.background.claim_event_delivery", lambda evt, consumer: "claimed")
    monkeypatch.setattr("agent.subagents.background.complete_event_delivery", lambda *a, **k: None)
    monkeypatch.setattr(server, "_run_prompt_submit", lambda rid, sid, session, text, **kw: submits.append((text, kw)) or True)
    monkeypatch.setattr(server, "_emit", lambda *a: None)
    session = {"history_lock": threading.RLock(), "running": False, "history": [], "agent": None,
               "profile_home": str(tmp_path), "session_key": "chat-a"}
    return server, session, submits


def _done(name, **extra):
    return {"type": "completion", "session_id": f"proc_{name}", "session_key": "chat-a", "command": name,
            "exit_code": 0, "output": f"output of {name}", "started_at": 1.0, **extra}


def test_the_app_runs_a_bots_result_as_its_own_turn(surface):
    from agent.completion_notices.rendering import format_process_notification
    server, session, submits = surface
    registry = SimpleNamespace(completion_queue=queue.Queue(), is_completion_consumed=lambda session_id: False)
    bot, person, deferred = _done("bots", turn_author=BOT), _done("anns"), []
    server._notif_handle_ready("sid", session, [bot, person], set(), registry, format_process_notification, deferred,
                               owned=True)
    ((text, kwargs),) = submits
    assert kwargs["turn_author"] == BOT and "output of bots" in text and "output of anns" not in text
    assert deferred == [person]  # its own turn follows

    session["running"] = False
    server._notif_handle_ready("sid", session, [person], set(), registry, format_process_notification, [], owned=True)
    assert "turn_author" not in submits[1][1]


def test_a_bots_result_never_joins_the_persons_prompt(surface, monkeypatch):
    from terminal_backends.process_registry import process_registry
    server, session, _submits = surface
    bot, person = _done("bots", turn_author=BOT), _done("anns")

    @contextlib.contextmanager
    def drained(_registry, _owns):
        yield [bot, person]
    monkeypatch.setattr("agent.completion_notices.awaiting.drained_for", drained)
    put = []
    monkeypatch.setattr(process_registry, "completion_queue", SimpleNamespace(put=put.append))
    text, settle = server._notif_take_for_turn("sid", session)
    settle(True)
    assert "output of anns" in text and "output of bots" not in text
    assert put == [bot]
