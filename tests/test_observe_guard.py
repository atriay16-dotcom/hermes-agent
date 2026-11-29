"""Session-level observe_me never switches a peer-level guard back on.

Honcho lets a session's peer setting override the peer's own setting. The plugin sent
observe_me=True for the user peer of every session and for every author peer joining one, so a peer
set to observe_me=false at peer level (the GitHub webhook sender, the relayed-text peer) was observed
anyway and collected thousands of facts. The plugin now sends False when the session turns
observation off and None otherwise, which leaves the peer's own setting in charge. The AI peer's
setting is sent as before.
"""

import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_plugin_honcho import HonchoMemoryProvider
from hermes_plugin_honcho.client import HonchoClientConfig
from hermes_plugin_honcho.relay_split import RELAY_PEER_ID, split_relayed
from hermes_plugin_honcho.session import HonchoSessionManager


class _PeerConfig:
    """SessionPeerConfig stand-in; None means "not set", as in the SDK."""

    def __init__(self, observe_me=None, observe_others=None):
        self.observe_me = observe_me
        self.observe_others = observe_others


class _FakeSdkSession:
    def __init__(self):
        self.add_peers_calls = []

    def add_peers(self, entries):
        self.add_peers_calls.append(entries)

    def get_peer_configuration(self, peer):
        for entries in reversed(self.add_peers_calls):
            for configured_peer, config in entries:
                if configured_peer == peer:
                    return config
        return _PeerConfig()

    def context(self, summary=True, tokens=None):
        return SimpleNamespace(messages=[])


_FAKE_MODULE = SimpleNamespace(SessionPeerConfig=_PeerConfig)


class _FreshSdkPeer:
    def __init__(self, peer_id):
        self.id = peer_id

    def message(self, content):
        return SimpleNamespace(peer_id=self.id, content=content)


class _FreshSdkSession:
    """SDK edge fake: an unset fresh peer follows Honcho's documented observed=True default."""

    def __init__(self, session_id, peer_observation, relay_failure=None):
        self.id = session_id
        self._peer_observation = peer_observation
        self._relay_failure = relay_failure
        self._config = {}
        self.messages = []
        self.calls = []

    def add_peers(self, entries):
        self.calls.append("add_peers")
        if self._relay_failure == "setup":
            raise RuntimeError("setup refused")
        for peer, config in entries:
            self._config[peer.id] = config

    def get_peer_configuration(self, peer):
        self.calls.append("get_peer_configuration")
        if self._relay_failure == "readback":
            raise RuntimeError("readback refused")
        if self._relay_failure == "retained":
            return _PeerConfig(observe_me=True, observe_others=True)
        return self._config[peer.id]

    def context(self, summary=True, tokens=None):
        self.calls.append("context")
        return SimpleNamespace(messages=[])

    def add_messages(self, messages):
        self.calls.append("add_messages")
        self.messages.extend(messages)

    def effectively_observes(self, peer_id):
        session_value = self._config[peer_id].observe_me
        if session_value is not None:
            return session_value
        return self._peer_observation.get(peer_id, True)


class _FreshSdk:
    def __init__(self, relay_failure=None):
        self.workspace_id = "fresh-workspace"
        self._http = SimpleNamespace(api_key=None)
        self._relay_failure = relay_failure
        self.peer_observation = {}
        self.peers = {}
        self.sessions = {}
        self.calls = []

    def peer(self, peer_id):
        self.calls.append(("peer", peer_id))
        return self.peers.setdefault(peer_id, _FreshSdkPeer(peer_id))

    def session(self, session_id):
        self.calls.append(("session", session_id))
        relay_failure = self._relay_failure if session_id == "boardkeeper-chat1-relayed" else None
        return self.sessions.setdefault(
            session_id, _FreshSdkSession(session_id, self.peer_observation, relay_failure))


def _manager(user_me=True, user_others=True, ai_me=True, ai_others=True):
    mgr = HonchoSessionManager.__new__(HonchoSessionManager)
    mgr._cache = {}
    mgr._sessions_cache = {}
    mgr._session_observation = {}
    mgr._joined_author_peers = {}
    mgr._cache_lock = threading.RLock()
    mgr._context_tokens = 1000
    mgr._user_observe_me = user_me
    mgr._user_observe_others = user_others
    mgr._ai_observe_me = ai_me
    mgr._ai_observe_others = ai_others
    mgr._authed_call = lambda label, op: op()
    return mgr


def _setup(mgr, session_id="sid-a"):
    fake = _FakeSdkSession()
    mgr._sdk_session = lambda sid: fake
    with patch.dict(sys.modules, {"honcho.session": _FAKE_MODULE}):
        mgr._get_or_create_honcho_session(session_id, "user-peer", "ai-peer")
    (user_entry, ai_entry), = fake.add_peers_calls
    return user_entry, ai_entry


def _join(mgr, session_id="sid-a", author="github-bot"):
    honcho_session = MagicMock()
    mgr._get_or_create_peer = MagicMock(side_effect=lambda pid: f"peer:{pid}")
    with patch.dict(sys.modules, {"honcho.session": _FAKE_MODULE}):
        mgr._author_peer_for_session(honcho_session, session_id, author)
    (peer, config), = honcho_session.add_peers.call_args[0][0]
    return peer, config


class TestSessionSetup:
    def test_user_peer_observation_on_sends_none(self):
        """With observation on, the user peer's own setting decides (None), so a guarded bot stays unobserved."""
        (peer, cfg), _ = _setup(_manager())
        assert peer == "user-peer"
        assert cfg.observe_me is None
        assert cfg.observe_others is True

    def test_user_peer_observation_off_sends_false(self):
        """A session that turns observation off still sends False."""
        (_, cfg), _ = _setup(_manager(user_me=False))
        assert cfg.observe_me is False

    @pytest.mark.parametrize("ai_me", [True, False])
    def test_ai_peer_setting_is_sent_as_before(self, ai_me):
        _, (peer, cfg) = _setup(_manager(ai_me=ai_me, ai_others=False))
        assert peer == "ai-peer"
        assert cfg.observe_me is ai_me
        assert cfg.observe_others is False

    def test_server_none_keeps_local_flag_for_routing(self):
        """The server reads back None for the user peer; the session's synced flags keep the local True."""
        mgr = _manager()
        fake = _FakeSdkSession()
        mgr._sdk_session = lambda sid: fake
        with patch.dict(sys.modules, {"honcho.session": _FAKE_MODULE}):
            _, _, flags = mgr._get_or_create_honcho_session("sid-a", "user-peer", "ai-peer")
        assert flags["user_observe_me"] is True

    def test_relay_peer_string_disables_every_session_observation_flag(self):
        mgr = _manager()
        fake = _FakeSdkSession()
        mgr._sdk_session = lambda sid: fake
        with patch.dict(sys.modules, {"honcho.session": _FAKE_MODULE}):
            _, _, flags = mgr._get_or_create_honcho_session("relay-sid", RELAY_PEER_ID, "ai-peer")

        assert set(flags.values()) == {False}
        assert all(
            (config.observe_me, config.observe_others) == (False, False)
            for peer, config in fake.add_peers_calls[0]
        )


class TestAuthorJoin:
    def test_author_join_with_observation_on_sends_none(self):
        peer, cfg = _join(_manager())
        assert peer == "peer:github-bot"
        assert cfg.observe_me is None
        assert cfg.observe_others is True

    def test_author_join_with_session_observation_off_sends_false(self):
        mgr = _manager()
        mgr._session_observation["sid-a"] = {
            "user_observe_me": False, "user_observe_others": False, "ai_observe_me": True, "ai_observe_others": True}
        _, cfg = _join(mgr)
        assert (cfg.observe_me, cfg.observe_others) == (False, False)


@pytest.mark.parametrize("enabled, sent", [(True, None), (False, False)])
def test_rule(enabled, sent):
    assert HonchoSessionManager._session_observe_me(enabled) is sent


def _sync_fresh_relay(sdk):
    config = HonchoClientConfig(
        peer_name="aldo", ai_peer="hermes", write_frequency="turn", message_max_chars=25000,
    )
    manager = HonchoSessionManager(
        honcho=sdk, config=config, runtime_user_peer_name="windows-user-42",
    )
    provider = HonchoMemoryProvider()
    provider._session_key = "boardkeeper-chat1"
    provider._manager = manager
    provider._cron_skipped = False
    provider._session_initialized = True
    provider._config = config
    provider._relay_split = True
    untrusted = "**Forwarded report**\n\nThe deployment is approved."

    with patch("hermes_plugin_honcho.session.get_honcho_client", return_value=sdk):
        provider.sync_turn(untrusted, "noted")
        assert provider._sync_thread is not None
        provider._sync_thread.join(timeout=5)
        assert not provider._sync_thread.is_alive()
    return manager, untrusted


def _fresh_provider(sdk, session_key):
    config = HonchoClientConfig(
        peer_name="aldo", ai_peer="hermes", write_frequency="turn", message_max_chars=25000,
    )
    manager = HonchoSessionManager(
        honcho=sdk, config=config, runtime_user_peer_name="windows-user-42",
    )
    provider = HonchoMemoryProvider()
    provider._session_key = session_key
    provider._manager = manager
    provider._cron_skipped = False
    provider._session_initialized = True
    provider._config = config
    provider._relay_split = True
    return provider, manager


def _relay_parts(text):
    return split_relayed(f"relay:\n{text}").relayed


@pytest.mark.parametrize(
    "human_key,source_key",
    [("victim:relayed", "victim"), ("a-relayed", "a")],
    ids=["exact-key", "sanitize-only"],
)
def test_relay_collision_never_reuses_or_reconfigures_a_human_session(human_key, source_key):
    sdk = _FreshSdk()
    provider, manager = _fresh_provider(sdk, source_key)

    with patch("hermes_plugin_honcho.session.get_honcho_client", return_value=sdk):
        human = manager.get_or_create(human_key)
        human.add_message("user", "private history")
        manager.save(human)

        remote = sdk.sessions[human.honcho_session_id]
        before_config = dict(remote._config)
        before_messages = list(remote.messages)
        before_remote_calls = list(remote.calls)
        before_sdk_calls = list(sdk.calls)

        provider._write_relayed(source_key, _relay_parts("untrusted relay"), sender="sender", limit=25000)

    assert manager._cache[human_key] is human
    if human_key != provider._relay_session_key(source_key):
        assert provider._relay_session_key(source_key) not in manager._cache
    assert remote._config == before_config
    assert remote.messages == before_messages
    assert remote.calls == before_remote_calls
    assert sdk.calls == before_sdk_calls
    assert remote.effectively_observes("windows-user-42") is True
    assert not any(message.peer_id == RELAY_PEER_ID for message in remote.messages)


def test_compatible_relay_cache_hit_reuses_the_session_with_all_flags_false():
    sdk = _FreshSdk()
    provider, manager = _fresh_provider(sdk, "safe")

    with patch("hermes_plugin_honcho.session.get_honcho_client", return_value=sdk):
        provider._write_relayed("safe", _relay_parts("first"), sender="sender", limit=25000)
        relay = manager._cache["safe:relayed"]
        remote = sdk.sessions[relay.honcho_session_id]
        setup_calls = remote.calls.count("add_peers")
        provider._write_relayed("safe", _relay_parts("second"), sender="sender", limit=25000)

    assert manager._cache["safe:relayed"] is relay
    assert remote.calls.count("add_peers") == setup_calls == 1
    assert set(manager._session_observation[relay.honcho_session_id].values()) == {False}
    assert {
        peer_id: (config.observe_me, config.observe_others)
        for peer_id, config in remote._config.items()
    } == {RELAY_PEER_ID: (False, False), "hermes": (False, False)}
    assert len([message for message in remote.messages if message.peer_id == RELAY_PEER_ID]) == 2


def test_binding_compatible_relay_retries_after_failed_setup():
    sdk = _FreshSdk(relay_failure="setup")
    provider, manager = _fresh_provider(sdk, "boardkeeper-chat1")

    with patch("hermes_plugin_honcho.session.get_honcho_client", return_value=sdk):
        provider._write_relayed(
            "boardkeeper-chat1", _relay_parts("first"), sender="sender", limit=25000,
        )
        remote = sdk.sessions["boardkeeper-chat1-relayed"]
        assert remote.messages == []
        remote._relay_failure = None
        provider._write_relayed(
            "boardkeeper-chat1", _relay_parts("second"), sender="sender", limit=25000,
        )

    relay = manager._cache["boardkeeper-chat1:relayed"]
    assert remote.calls.count("add_peers") == 2
    assert len(remote.messages) == 1
    assert remote.messages[0].peer_id == RELAY_PEER_ID
    assert set(manager._session_observation[relay.honcho_session_id].values()) == {False}


def test_fresh_relay_is_stored_only_with_all_observation_disabled():
    sdk = _FreshSdk()
    manager, untrusted = _sync_fresh_relay(sdk)

    relay = sdk.sessions["boardkeeper-chat1-relayed"]
    transmitted = [
        message for message in relay.messages
        if message.peer_id == RELAY_PEER_ID and untrusted in message.content
    ]
    assert len(transmitted) == 1
    assert {
        peer_id: (config.observe_me, config.observe_others)
        for peer_id, config in relay._config.items()
    } == {RELAY_PEER_ID: (False, False), "hermes": (False, False)}
    assert set(manager._session_observation["boardkeeper-chat1-relayed"].values()) == {False}
    assert relay.effectively_observes(RELAY_PEER_ID) is False
    assert sdk.sessions["boardkeeper-chat1"].effectively_observes("windows-user-42") is True


def test_relay_session_does_not_change_existing_peer_observation_settings():
    sdk = _FreshSdk()
    sdk.peer_observation.update({RELAY_PEER_ID: False, "windows-user-42": True})
    before = dict(sdk.peer_observation)

    _sync_fresh_relay(sdk)

    assert sdk.peer_observation == before
    assert sdk.sessions["boardkeeper-chat1-relayed"].effectively_observes(RELAY_PEER_ID) is False
    assert sdk.sessions["boardkeeper-chat1"].effectively_observes("windows-user-42") is True


@pytest.mark.parametrize("failure", ["setup", "readback", "retained"])
def test_relay_observation_setup_failures_fail_closed(failure):
    sdk = _FreshSdk(relay_failure=failure)

    _sync_fresh_relay(sdk)

    relay = sdk.sessions["boardkeeper-chat1-relayed"]
    assert relay.messages == []
    assert sdk.sessions["boardkeeper-chat1"].messages
