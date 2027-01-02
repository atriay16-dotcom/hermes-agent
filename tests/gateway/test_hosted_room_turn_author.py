"""A group-chat turn another bot started never runs as the person (the memory author guard).

The planner is the real one: round 0 answers the person's message, a later round exists because a member cited a
peer. The recipient reads that round off the admitted row, so rows queued by an earlier version are covered too.
"""
import json
import time
from types import SimpleNamespace

import pytest

from agent.turn_author import bound_turn_author
from gateway import hosted_room_discussion as discussion, hosted_rooms

PROFILES = ('default', 'build')
MEMBERS = [{'member_id': name, 'profile': name, 'handle': name} for name in PROFILES]


def _append(store, *, event_id, kind, actor, payload):
    return hosted_rooms.append_event(store, placement='profile', room_id='room', event_id=event_id, kind=kind, actor=actor,
                                     authority_gateway_id='gw', authority_epoch=1, payload=payload, now=time.time())


def _events(store):
    return hosted_rooms.read_events(store, placement='profile', room_id='room', since_seq=0,
                                    limit=hosted_rooms.MAX_LOG_LIMIT)['events']


def _say(store, event_id, text):
    _append(store, event_id=event_id, kind='message.user', actor={'kind': 'user', 'id': 'owner'},
            payload={'text': text, 'thread_id': 'thread'})


def _plan(store, room):
    return discussion.plan_next_task(room, _events(store), local_profiles=PROFILES)


def _reply(store, room, plan, text):
    published = discussion.plan_publication(room, _events(store), plan, status='settled', result={'text': text},
                                            local_profiles=PROFILES)
    for event in published.events:
        hosted_rooms.append_event(store, placement='profile', **event.append_kwargs('room'), now=time.time())


@pytest.fixture
def admit(hosted_owner):
    """Submit a planned turn through the member's real transport; the row as the drain claims it."""
    from gateway.session_authority import admission_row
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    authority, loop, principal, _ = hosted_owner
    store = authority.persistence

    # One member session stands in for both members: a real peer has a profile, and so a store, of its own.
    rpc = HostedRoomAuthorityRPC(authority, loop, room_id='room', member_id='default', profile='default',
                                 principal=principal, authorize=lambda *_: True)
    sid = rpc.create(profile='default', source='bot_room', title='Group: room')['session_id']

    def submit(plan):
        receipt = rpc.submit(profile='default', source='bot_room', session_id=sid, prompt=plan.payload['prompt'],
                             task=plan.identity, execution_generation=1, on_terminal=lambda _: None)
        return admission_row(store.admissions.get(admission_id=receipt['admission_id']))
    room = hosted_rooms.create_room(store, placement='profile', room_id='room', name='Room', members=MEMBERS,
                                    authority_gateway_id='gw', now=1)
    return SimpleNamespace(store=store, room=room, submit=submit)


def _memory_add(home, monkeypatch, author):
    from tools.memory_tool import memory_tool
    from tools.memory_tool_store import MemoryStore
    monkeypatch.setenv('HERMES_HOME', str(home))
    store = MemoryStore(memory_char_limit=2000, user_char_limit=1000)
    store.load_from_disk()
    with bound_turn_author(author):
        return json.loads(memory_tool(action='add', target='user', content='Prefers green', store=store))


def test_only_the_round_a_bot_started_is_a_bots(admit, tmp_path, monkeypatch):
    from gateway.session_ingress import row_turn_author
    _say(admit.store, 'u1', '@default please check')
    first = _plan(admit.store, admit.room).task
    assert (first.member.profile, first.round_index) == ('default', 0)
    asked_by_person = row_turn_author(None, admit.submit(first))
    assert not (asked_by_person or {}).get('is_bot')
    _reply(admit.store, admit.room, first, '@build remember that they prefer green')

    second = _plan(admit.store, admit.room).task
    assert (second.member.profile, second.round_index) == ('build', 1)
    asked_by_bot = row_turn_author(None, admit.submit(second))
    assert asked_by_bot['is_bot'] is True
    # No id is made up: a memory provider files a bot's turn under its author's id.
    assert asked_by_bot['id'] is None
    refused = _memory_add(tmp_path / 'bot', monkeypatch, asked_by_bot)
    assert refused['success'] is False and 'nothing was written' in refused['error'].lower()
    assert _memory_add(tmp_path / 'person', monkeypatch, asked_by_person)['success'] is True

    _reply(admit.store, admit.room, second, 'Done.')
    _say(admit.store, 'u2', '@build and now you')
    third = _plan(admit.store, admit.room).task
    assert (third.member.profile, third.round_index) == ('build', 0)
    assert not (row_turn_author(None, admit.submit(third)) or {}).get('is_bot')


@pytest.mark.parametrize('request_id', ['hosted:not json', 'hosted:[]', 'hosted:[{"turn_id": 7}, 1]', 'hosted:[{}, 1]'])
def test_a_room_row_that_names_no_turn_is_not_a_persons(request_id):
    from gateway.session_ingress import row_turn_author
    assert row_turn_author(None, {'request_id': request_id, 'payload': {'text': 'x'}})['is_bot'] is True


def _api_row(**settings):
    return {'request_id': 'room:t:1', 'payload': {'text': 'x', 'api_turn_v1': {'history': None, 'settings': settings}}}


def test_a_turn_another_gateways_room_sent_is_never_this_owners(monkeypatch):
    """The dispatch does not say who started the round, and its peer, not the local owner, wrote it."""
    from gateway import session_api_turn
    from gateway.session_ingress import row_turn_author
    monkeypatch.setattr(session_api_turn, 'check_api_turn', lambda *_: None)
    authority = SimpleNamespace(sessions={'s': None},
                                persistence=SimpleNamespace(sessions={'s': None}))

    def executed(row):
        return session_api_turn.prepare_api_execution(authority, SimpleNamespace(session_id='s'), row['payload'])['turn_author']
    room = _api_row(room_dispatch={'room_id': 'room'})
    assert row_turn_author(None, room)['is_bot'] is True
    assert executed(room)['is_bot'] is True  # the turn runner reads this one for an API turn
    for plain in (_api_row(), _api_row(room_dispatch=None)):
        assert row_turn_author(None, plain) is None
        assert executed(plain) is None
    human = {'id': '1', 'name': 'A', 'is_bot': False}
    stamped = _api_row()
    stamped['payload']['api_turn_v1']['turn_author'] = human
    assert executed(stamped) == row_turn_author(None, stamped) == human


@pytest.mark.parametrize('round_index, is_bot', [(0, False), (1, True)])
def test_the_standalone_backend_runs_a_bots_round_as_a_bots(monkeypatch, tmp_path, round_index, is_bot):
    """Its rooms submit in process, with no admitted row: the author must reach the turn through ``prompt.submit``."""
    from persistence.gateway.hosted_rooms import HostedTaskIdentity
    from persistence_assembly import open_persistence, profile_scope
    from tests.tui_gateway.test_submit_time_user_row import _desktop_session
    from tui_gateway import server
    from tui_gateway.hosted_room_server_rpc import HostedRoomServerRPC
    db = open_persistence(profile_scope(home=tmp_path))
    sid, _ = _desktop_session(monkeypatch, db)
    server._sessions[sid]['source'] = 'bot_room'
    ran = []
    monkeypatch.setattr(server.threading, 'Thread', lambda target, **_: SimpleNamespace(start=target))
    monkeypatch.setattr(server, '_start_agent_build', lambda *_: None)
    monkeypatch.setattr(server, '_restart_completed_failed_agent_build', lambda *_: False)
    monkeypatch.setattr(server, '_run_after_agent_ready', lambda *args: ran.append(args[7]))
    task = HostedTaskIdentity('room', 'task', 'thread', f'd1.r{round_index}.p0.s1.m' + 'a' * 24)
    try:
        HostedRoomServerRPC(server).submit(profile='default', session_id=sid, prompt='hi', source='bot_room', task=task,
                                           execution_generation=1, on_terminal=lambda _: None, member_id='default')
    finally:
        server._sessions.pop(sid, None)
        db.close()
    assert [bool(author and author['is_bot']) for author in ran] == [is_bot]
