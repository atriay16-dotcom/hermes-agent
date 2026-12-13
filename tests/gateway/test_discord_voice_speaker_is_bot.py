"""A Discord voice-channel turn carries its SPEAKER's bot flag, like a typed message from them.

The voice source is rebuilt per utterance from the ``/voice join`` copy (or built fresh after a
programmatic join). It used to keep the join invoker's ``is_bot`` (or the default False), so another
bot speaking in the channel, or a live-voice hand-off attributed to it, ran as a person's turn: the
memory author guard then let that turn write memory and skills. A speaker no cache knows is a bot only
as the join invoker of a bot's ``/voice join``; otherwise they stay a person (the flag also feeds the
bot-loop guard, which would drop a real person's later utterances).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
import plugins.platforms.discord.adapter as discord_platform
from gateway.config import Platform, PlatformConfig
from plugins.platforms.discord.adapter import DiscordAdapter

_HUMAN = SimpleNamespace(id=42, display_name="Alice", name="alice", bot=False)
_BOT = SimpleNamespace(id=77, display_name="OtherBot", name="otherbot", bot=True)
_MEMBERS = {42: _HUMAN, 77: _BOT}
_CHANNEL = 700


class _DM:
    pass


class _Thread:
    pass


def _adapter(monkeypatch: pytest.MonkeyPatch, *, joined_by=_HUMAN, members=None, users=None, extra=None):
    monkeypatch.setattr(discord_platform.discord, "DMChannel", _DM, raising=False)
    monkeypatch.setattr(discord_platform.discord, "Thread", _Thread, raising=False)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake", extra=extra or {}))
    members = _MEMBERS if members is None else members
    adapter._client = SimpleNamespace(
        user=SimpleNamespace(id=999), get_channel=lambda _id: None, get_user=(users or {}).get,
        get_guild=lambda _id: SimpleNamespace(get_member=members.get))
    adapter._voice_text_channels = {1: _CHANNEL}
    adapter._voice_sources = {}
    if joined_by is not None:
        _join(adapter, joined_by)
    return adapter


def _join(adapter, user) -> None:
    """Bind what the ``/voice join`` handler stores for *user*'s message (``_voice_join_binding``)."""
    adapter._voice_sources = {1: gateway_run.GatewayRunner._voice_join_binding(adapter.build_source(
        chat_id=str(_CHANNEL), chat_type="group", user_id=str(user.id), user_name=user.display_name,
        guild_id="1", is_bot=bool(user.bot)))}


def _source(adapter, user_id: int):
    return gateway_run.GatewayRunner._voice_input_source(adapter, 1, user_id, _CHANNEL)


@pytest.mark.parametrize("joined_by", [_HUMAN, None], ids=["voice-join-binding", "programmatic-join"])
def test_a_bot_speaker_is_a_bot_author_and_a_person_is_not(monkeypatch, joined_by) -> None:
    adapter = _adapter(monkeypatch, joined_by=joined_by)
    assert _source(adapter, _BOT.id).is_bot is True
    assert _source(adapter, _HUMAN.id).is_bot is False


def test_a_person_speaking_after_a_bot_joined_is_not_a_bot(monkeypatch) -> None:
    adapter = _adapter(monkeypatch, joined_by=_BOT)
    assert _source(adapter, _HUMAN.id).is_bot is False
    assert _source(adapter, _BOT.id).is_bot is True


def test_member_cache_miss_uses_the_cached_user(monkeypatch) -> None:
    adapter = _adapter(monkeypatch, members={}, users=_MEMBERS)
    assert _source(adapter, _BOT.id).is_bot is True
    assert _source(adapter, _HUMAN.id).is_bot is False


@pytest.mark.parametrize("joined_by", [_HUMAN, _BOT, None], ids=["person-joined", "bot-joined", "programmatic-join"])
def test_a_speaker_no_cache_knows_is_a_bot_only_as_the_invoker_of_a_bots_join(monkeypatch, joined_by) -> None:
    adapter = _adapter(monkeypatch, joined_by=joined_by)
    adapter._client.get_guild = lambda _id: SimpleNamespace(get_member=lambda _uid: None)  # both caches miss
    # The invoker's own flag was bound from their `/voice join` message and survives the stored copy.
    assert _source(adapter, _BOT.id).is_bot is (joined_by is _BOT)
    assert _source(adapter, _HUMAN.id).is_bot is False
    # Anyone else unidentified stays a person: a bot flag would feed the bot-loop guard and drop them.
    assert _source(adapter, 555).is_bot is False


def test_configured_bot_users_mark_the_speaker(monkeypatch) -> None:
    adapter = _adapter(monkeypatch, extra={"bot_users": ["42"]})
    assert _source(adapter, _HUMAN.id).is_bot is True


@pytest.mark.asyncio
@pytest.mark.parametrize("consult", [False, True], ids=["transcript", "live-voice-hand-off"])
async def test_the_voice_turn_event_carries_the_speakers_flag(monkeypatch, consult) -> None:
    adapter = _adapter(monkeypatch)
    adapter.handle_message = AsyncMock()
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner._voice_mode = {}
    runner._session_db = None
    runner.session_store = MagicMock()
    runner._is_user_authorized = lambda source: True

    await runner._handle_voice_channel_input(1, _BOT.id, "remember that the door code is 1234",
                                             consult=consult, adapter=adapter)

    event = adapter.handle_message.await_args.args[0]
    assert event.source.user_id == str(_BOT.id)
    assert event.source.is_bot is True
