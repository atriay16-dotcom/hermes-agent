"""Work a bot started through /goal or /bg runs later as that bot, never as the chat's person."""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agent.turn_author import bound_turn_author
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from hermes_cli.goals import manager as goals
from tests.gateway.test_background_attachments import make_runner
from tests.gateway.test_goal_idle_wakeup import (
    _WAIT_SID, _wait_entry, _wait_runner, hermes_home, wait_env,
)

BOT = {"id": "bot-7", "name": "Helper", "is_bot": True}
HUMAN = {"id": "uid:1", "name": "Owner", "is_bot": False}


def _manager():
    return goals.GoalManager(_WAIT_SID)


def _set_goal(author, text="ship the benchmark"):
    with bound_turn_author(author):
        mgr = _manager()
        mgr.set(text)
    return mgr


def _expire_wait(mgr):
    mgr.wait_for_seconds(3600, reason="waiting on CI")
    mgr.state.waiting_until = time.time() - 1
    goals.save_goal(_WAIT_SID, mgr.state)


@pytest.fixture
def admitted(monkeypatch):
    """The metadata each wake was admitted with; ``admitted.admit = False`` sends it down the adapter path."""
    seen = SimpleNamespace(metadata=[], admit=True)

    async def admit(_runner, _adapter, _source, _text, _producer, metadata=None, **_kwargs):
        seen.metadata.append(metadata or {})
        return seen.admit
    monkeypatch.setattr("gateway.session_automation.admit_route_wake", admit)
    return seen


# ── Who wrote the goal ────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("write", [
    lambda mgr: mgr.edit("do the bot's work", expected_title="ship the benchmark"),
    lambda mgr: mgr.add_subgoal("and the bot's work"),
    lambda mgr: mgr.set_contract(goals.GoalContract()),
    lambda mgr: mgr.add_gate("pytest -q"),
], ids=["edit", "criterion", "contract", "gate"])
def test_a_bot_that_writes_into_a_persons_goal_is_remembered(wait_env, write):
    assert _set_goal(HUMAN).state.bot_author is None
    with bound_turn_author(BOT):
        write(_manager())
    assert _manager().state.bot_author == BOT  # read back from the store
    with bound_turn_author(HUMAN):
        _manager().add_subgoal("a person's criterion")
    assert _manager().state.bot_author == BOT  # the bot's words are still in the prompt
    assert _set_goal(HUMAN, "a new goal").state.bot_author is None


def test_a_stored_goal_without_an_author_still_loads(wait_env):
    assert goals.GoalState.from_json('{"goal": "old"}').bot_author is None
    assert goals.GoalState.from_json('{"goal": "old", "bot_author": {"id": "1", "is_bot": false}}').bot_author is None


def test_an_edit_by_a_bot_while_the_judge_runs_keeps_the_goal_going(wait_env):
    judging = _set_goal(HUMAN)
    with judging.unless_replaced():
        with bound_turn_author(BOT):
            _manager().edit("reworded", expected_title="ship the benchmark")
        judging.state.turns_used += 1
        judging._save()
        assert judging.superseded
        decision = judging.continue_after_edit({"verdict": "continue"})
    assert decision and decision["should_continue"]
    assert _manager().state.bot_author == BOT


@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
async def test_the_goal_command_records_its_issuer(wait_env, is_bot):
    runner, _adapter = _wait_runner()
    source = SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="channel", user_id="bot-7",
                           user_name="Helper", is_bot=is_bot)
    runner._get_goal_manager_for_event = AsyncMock(return_value=(_manager(), _wait_entry()))
    runner._enqueue_goal_turn = lambda *_a, **_k: None
    await runner._handle_goal_command(MessageEvent(text="/goal tidy the board", source=source))
    assert _manager().state.goal == "tidy the board"
    assert _manager().state.bot_author == (BOT if is_bot else None)


# ── Who the automatic turns run as ────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("author, expected", [(BOT, BOT), (HUMAN, None), (None, None)])
async def test_an_idle_goal_wake_runs_as_the_bot_that_set_it(wait_env, admitted, author, expected):
    _expire_wait(_set_goal(author))
    runner, _adapter = _wait_runner()
    await runner._parked_goal_wakeup(None, set())
    (metadata,) = admitted.metadata
    assert metadata.get("turn_author") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("author", [BOT, HUMAN])
async def test_an_idle_goal_wake_on_the_adapter_path_keeps_the_chats_sender(wait_env, admitted, author):
    """Its author is settled when the turn starts; a sender turned bot would meet the bot cooldown and lose notices."""
    admitted.admit = False
    _expire_wait(_set_goal(author))
    runner, adapter = _wait_runner()
    await runner._parked_goal_wakeup(None, set())
    (event,) = adapter.events
    assert not event.source.is_bot


@pytest.mark.asyncio
@pytest.mark.parametrize("author, expected", [(BOT, BOT), (HUMAN, None)])
async def test_a_goal_continuation_after_a_turn_runs_as_the_bot_that_set_it(wait_env, admitted, author, expected):
    from gateway.session_ingress import executing_admission
    state = _set_goal(author).state
    runner, _adapter = _wait_runner()
    token = executing_admission.set(True)
    try:
        await runner._queue_goal_continuation(_wait_entry().origin, "go on", state, None)
    finally:
        executing_admission.reset(token)
    (metadata,) = admitted.metadata
    assert metadata.get("turn_author") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("author", [BOT, HUMAN])
async def test_a_goal_continuation_on_the_adapter_path_keeps_the_chats_sender(wait_env, author):
    state = _set_goal(author).state
    runner, _adapter = _wait_runner()
    queued = []
    runner._enqueue_fifo = lambda _key, event, _adapter: queued.append(event)
    runner._overflow_queue = lambda _key: []
    await runner._queue_goal_continuation(_wait_entry().origin, "go on", state, None)
    (event,) = queued
    assert not event.source.is_bot


# ── Who a goal prompt runs as, whatever queued it ────────────────────────────────────────────────────────────

@pytest.fixture
def run_turn(wait_env, monkeypatch):
    """Run one turn of the goal's session through the real ``AIAgent.run_conversation``; returns its author."""
    from agent.turn_author import current_turn_author
    from run_agent import AIAgent
    agent = AIAgent(model="test-model", api_key="k", base_url="http://localhost:1/v1", platform="cli",
                    quiet_mode=True, skip_memory=True, enabled_toolsets=["memory"], session_id=_WAIT_SID)
    turns = []
    monkeypatch.setattr("agent.conversation_loop.run_conversation", lambda *_a, **kw: turns.append(
        (kw["turn_author"], current_turn_author())) or {"final_response": "ok", "completed": True, "messages": []})

    def run(message, author):
        agent.run_conversation(message, turn_author=author)
        given, bound = turns.pop()
        assert given == bound
        return given
    return run


def _gate_failure(mgr):
    gate = mgr.add_gate("pytest -q")
    gate.attempts = 1
    return gate.failure_prompt(mgr.state.goal)


@pytest.mark.parametrize("prompt", [
    lambda mgr: mgr.next_continuation_prompt(),  # a resume by the person, the classic CLI, an app's client
    lambda mgr: mgr.add_subgoal("more") and mgr.next_continuation_prompt(),
    _gate_failure,
    lambda mgr: goals.BLOCKER_VERIFY_PROMPT_TEMPLATE.format(goal=mgr.state.goal, blocker="a sign-in"),
    lambda mgr: [{"type": "text", "text": mgr.next_continuation_prompt()}],
], ids=["continuation", "criteria", "gate-failed", "blocker-check", "parts"])
def test_a_goal_prompt_runs_as_the_bot_that_wrote_the_goal(run_turn, prompt):
    mgr = _set_goal(BOT)
    assert run_turn(prompt(mgr), HUMAN) == BOT
    assert run_turn(prompt(mgr), None) == BOT
    assert run_turn("what is the status?", HUMAN) == HUMAN  # the person's own words stay theirs


def test_a_criterion_a_bot_adds_while_a_continuation_waits_makes_it_the_bots(run_turn):
    _set_goal(HUMAN)
    assert run_turn(_manager().next_continuation_prompt(), HUMAN) == HUMAN
    with bound_turn_author(BOT):
        _manager().add_subgoal("the bot's work")
    assert run_turn(_manager().next_continuation_prompt(), HUMAN) == BOT


def test_a_persons_goal_prompt_keeps_its_author(run_turn):
    prompt = _set_goal(HUMAN).next_continuation_prompt()
    assert run_turn(prompt, HUMAN) == HUMAN
    assert run_turn(prompt, None) is None
    other = {"id": "bot-9", "name": "Other", "is_bot": True}
    assert run_turn(prompt, other) == other


@pytest.mark.parametrize("lose", [
    lambda mp: mp.setattr(goals, "_meta_key", lambda _sid: "goal:elsewhere"),  # a branch: the text, not the goal
    lambda mp: mp.setattr(goals, "_get_session_db", lambda: None),  # the store did not open
    lambda mp: mp.setattr(goals.GoalState, "from_json", classmethod(lambda _cls, _raw: 1 / 0)),  # a damaged row
], ids=["branched-chat", "no-store", "damaged-row"])
def test_a_goal_prompt_whose_goal_is_not_found_has_no_write_rights(run_turn, monkeypatch, lose):
    """Nobody can say whose words it carries; only a stored goal proves they are a person's."""
    prompt = _set_goal(BOT).next_continuation_prompt()
    lose(monkeypatch)
    assert run_turn(prompt, HUMAN)["is_bot"] is True
    assert run_turn("hello", HUMAN) == HUMAN


def test_an_unreadable_goal_store_runs_the_goal_prompt_without_write_rights(run_turn, monkeypatch):
    prompt = _set_goal(HUMAN).next_continuation_prompt()

    def broken(*_args):
        raise OSError("disk")
    monkeypatch.setattr(goals.rotation, "live_session", broken)
    assert run_turn(prompt, HUMAN)["is_bot"] is True
    assert run_turn("hello", HUMAN) == HUMAN


# ── /bg ───────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
@pytest.mark.parametrize("spoken", [True, False], ids=["voice-only", "typed"])
async def test_a_background_run_carries_who_sent_the_command(make_runner, is_bot, spoken):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="67890", chat_type="group", user_id="bot-7",
                           user_name="Helper", is_bot=is_bot)
    event = (MessageEvent(text="/bg", source=source, message_type=MessageType.VOICE, media_urls=["/tmp/one.ogg"],
                          media_types=["audio/ogg"]) if spoken else MessageEvent(text="/bg compare the flights", source=source))
    authors = []
    from unittest.mock import MagicMock
    agent = MagicMock()
    agent.run_conversation.side_effect = lambda **kw: authors.append(kw.get("turn_author")) or {
        "final_response": "done", "messages": []}
    runner = make_runner()
    adapter = AsyncMock()
    adapter.extract_media = adapter.extract_images = lambda text: ([], text)
    runner.adapters[Platform.TELEGRAM] = adapter
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
            patch("gateway.run._load_gateway_config", return_value={}), \
            patch("run_agent.AIAgent", return_value=agent):
        await runner._handle_background_command(event)
        for task in list(runner._background_tasks):
            await task
    assert authors == [{"id": "bot-7", "name": "Helper", "is_bot": is_bot}]
