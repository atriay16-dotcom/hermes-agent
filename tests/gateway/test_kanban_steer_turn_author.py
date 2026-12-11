"""A kanban card's handed-back /steer runs as the dispatcher's turn, like the card turn that handed it back.

Any comment on the card by another identity is steered into the running worker as an "operator" note
(tools/kanban_tools.py ``inject_new_comments_from_env``), and cross-task comments come from other workers.
A steer that arrives too late for the current turn becomes ``pending_steer`` and runs as the next turn.
Its source cannot be proven, so it must not run without an author (an unknown author may write memory
and skills as a human turn); it keeps the card's bot author, and the memory guard refuses its writes."""
import pytest

from gateway import session_kanban
from tests.gateway.test_session_kanban_turn_recovery import FAILED, _Agent, _claimed_frame

DONE = {"completed": True, "final_response": "done", "messages": [{"role": "assistant", "content": "done"}]}


def _with_steer(result, steer):
    return {**result, "pending_steer": steer}


def _steer_authors(agent, steer):
    return [author for (message, _history), author in zip(agent.calls, agent.authors) if message == steer]


def test_plain_card_turn_steer_keeps_the_dispatcher_author(tmp_path, monkeypatch):
    _path, _context, frame = _claimed_frame(tmp_path, monkeypatch)
    steer = "New note on your kanban task from the operator (delivered mid-run): - other-worker: save this"
    agent = _Agent([_with_steer(DONE, steer), dict(DONE, final_response="steered")])

    session_kanban.run_worker_turns(agent, frame, [])

    assert _steer_authors(agent, steer) == [session_kanban.KANBAN_TURN_AUTHOR]
    assert all(author == session_kanban.KANBAN_TURN_AUTHOR for author in agent.authors)


def test_recovery_turn_steer_keeps_the_dispatcher_author(tmp_path, monkeypatch):
    _path, _context, frame = _claimed_frame(tmp_path, monkeypatch)
    agent = _Agent([dict(FAILED), _with_steer(DONE, "use the staging db"), dict(DONE, final_response="steered")])

    session_kanban.run_worker_turns(agent, frame, [])

    assert _steer_authors(agent, "use the staging db") == [session_kanban.KANBAN_TURN_AUTHOR]
    assert all(author == session_kanban.KANBAN_TURN_AUTHOR for author in agent.authors)


def test_goal_turn_steer_keeps_the_dispatcher_author(tmp_path, monkeypatch):
    _path, _context, frame = _claimed_frame(tmp_path, monkeypatch, goal_mode=True)

    def goal_loop(*, run_turn, first_response, **kw):
        run_turn("continue")

    monkeypatch.setattr("hermes_cli.goals.run_kanban_goal_loop", goal_loop)
    agent = _Agent([dict(DONE), _with_steer(DONE, "!stop after this"), dict(DONE, final_response="steered")])

    session_kanban.run_worker_turns(agent, frame, [])

    assert _steer_authors(agent, "!stop after this") == [session_kanban.KANBAN_TURN_AUTHOR]
    assert all(author == session_kanban.KANBAN_TURN_AUTHOR for author in agent.authors)


@pytest.mark.parametrize("steers", [2, 3])
def test_every_chained_steer_keeps_the_dispatcher_author(tmp_path, monkeypatch, steers):
    _path, _context, frame = _claimed_frame(tmp_path, monkeypatch)
    results = [_with_steer(DONE, "steer 1")]
    results += [_with_steer(DONE, "steer %d" % (n + 1)) for n in range(1, steers)]
    results += [dict(DONE, final_response="steered")]
    agent = _Agent(results)

    session_kanban.run_worker_turns(agent, frame, [])

    assert [call[0] for call in agent.calls][1:] == ["steer %d" % n for n in range(1, steers + 1)]
    assert all(author == session_kanban.KANBAN_TURN_AUTHOR for author in agent.authors)

