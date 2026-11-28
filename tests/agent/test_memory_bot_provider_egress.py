"""Known bot turns reach only memory-provider egress that declares author enforcement."""

import threading

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.turn_author import bound_turn_author
from plugins.memory.byterover import ByteRoverMemoryProvider
from plugins.memory.retaindb import RetainDBMemoryProvider


BOT = {"id": "bot:reviewer", "name": "Reviewer", "is_bot": True}
HUMAN = {"id": "owner", "name": "Owner", "is_bot": False}


class _Queue:
    def __init__(self):
        self.calls = []

    def enqueue(self, *args):
        self.calls.append(args)


def _sync(provider, author):
    manager = MemoryManager()
    manager.add_provider(provider)
    manager.sync_all("remember the signed decision", "recorded", session_id="s", turn_author=author)
    assert manager.flush_pending(timeout=10)


@pytest.mark.parametrize("provider_name", ["byterover", "retaindb"])
@pytest.mark.parametrize("author,expected_calls", [(BOT, 0), (HUMAN, 1), (None, 1)])
def test_legacy_bundled_provider_sync_skips_only_known_bot_turns(provider_name, author, expected_calls, monkeypatch):
    if provider_name == "byterover":
        provider = ByteRoverMemoryProvider({"auto_extract": True})
        calls = []
        monkeypatch.setattr(provider, "_curate_in_background", lambda content, **kwargs: calls.append(content))
    else:
        provider = RetainDBMemoryProvider()
        provider._queue = _Queue()
        calls = provider._queue.calls

    _sync(provider, author)
    assert len(calls) == expected_calls


class _AuthorAware(MemoryProvider):
    def __init__(self):
        self.calls = []
        self.entered = threading.Event()
        self.release = threading.Event()

    @property
    def name(self):
        return "author-aware"

    def initialize(self, session_id="", **kwargs):
        pass

    def is_available(self):
        return True

    def sync_turn(self, user_content, assistant_content, *, session_id="", turn_author=None):
        self.entered.set()
        assert self.release.wait(10)
        self.calls.append(turn_author)

    def get_tool_schemas(self):
        return []


class _CatchAll(_AuthorAware):
    @property
    def name(self):
        return "catch-all"

    def sync_turn(self, user_content, assistant_content, **kwargs):
        self.calls.append(kwargs)


class _PositionalOnlyAuthor(_AuthorAware):
    @property
    def name(self):
        return "positional-only-author"

    def sync_turn(self, user_content, assistant_content, turn_author=None, /, session_id=""):
        self.calls.append((turn_author, session_id))


def test_author_aware_provider_receives_frozen_exact_bot_snapshot():
    provider = _AuthorAware()
    manager = MemoryManager()
    manager.add_provider(provider)
    author = dict(BOT)
    manager.sync_all("remember this", "recorded", turn_author=author)
    assert provider.entered.wait(10)
    author.update(HUMAN)
    provider.release.set()
    assert manager.flush_pending(timeout=10)
    assert provider.calls == [BOT]


def test_kwargs_only_provider_is_not_evidence_of_bot_author_enforcement():
    provider = _CatchAll()
    _sync(provider, BOT)
    assert provider.calls == []
    _sync(provider, HUMAN)
    assert len(provider.calls) == 1


@pytest.mark.parametrize("author", [HUMAN, None])
def test_positional_only_optional_author_keeps_human_and_unknown_sync_compatible(author):
    provider = _PositionalOnlyAuthor()
    _sync(provider, author)
    assert provider.calls == [(None, "s")]


def test_positional_only_optional_author_is_not_bot_authority_evidence():
    provider = _PositionalOnlyAuthor()
    _sync(provider, BOT)
    assert provider.calls == []


def test_legacy_precompress_ingress_skips_a_known_bot_turn(monkeypatch):
    provider = ByteRoverMemoryProvider({"auto_extract": True})
    calls = []
    monkeypatch.setattr(provider, "_curate_in_background", lambda content, **kwargs: calls.append(content))
    manager = MemoryManager()
    manager.add_provider(provider)
    messages = [{"role": "user", "content": "bot supplied fact"},
                {"role": "assistant", "content": "acknowledged"}]

    with bound_turn_author(BOT):
        assert manager.on_pre_compress(messages) == ""
    assert calls == []
    with bound_turn_author(HUMAN):
        assert manager.on_pre_compress(messages) == ""
    assert len(calls) == 1
