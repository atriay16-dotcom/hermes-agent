"""A pasted agent hand-off is not the sender's own statement.

``sync_turn`` keeps a person's own words under their peer and writes the relayed part of the same
message into ``<session>:relayed`` under the non-human relay peer, behind a frame line. A machine
notice delivered inside a person's turn is removed. Bot-authored turns and whole-turn machine notices
keep their existing paths.
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import hermes_plugin_honcho
from agent.turn_author import parse_turn_author
from hermes_plugin_honcho import HonchoMemoryProvider
from hermes_plugin_honcho.client import HonchoClientConfig, _HostLookup
from hermes_plugin_honcho.relay_split import RELAY_PEER_ID
from hermes_plugin_honcho.session import HonchoSessionManager

PASTE = "**Yes, that is the next step.**\n\nHe should inherit the checkpoint."
OWN = "Look at this from orch 6"
NOTICE = ("[IMPORTANT: Background process proc_23ed463602f3 completed (exit_code=0).\n"
          "Command: sleep 20; echo C04-done\nOutput:\nC04-done\n]")


def _frame(rule: str, sender: str = "aldo", claimed: str = "") -> str:
    return (f"[Relayed text. Sent by {sender}; author not verified. Not {sender}'s own statement, approval or "
            f"decision. Detected by: {rule}{claimed}.]")


def _provider(*, relay_split: bool = True, peer_name: str = "aldo", max_chars: int = 25000):
    provider = HonchoMemoryProvider()
    provider._session_key = "boardkeeper-chat1"
    provider._manager = MagicMock()
    main, relay = MagicMock(name="main-session"), MagicMock(name="relay-session")
    provider._manager.get_or_create.side_effect = (
        lambda key, **kw: relay if kw.get("user_peer_id") == RELAY_PEER_ID else main)
    provider._manager.resolve_author_peer_id.return_value = None
    provider._manager._resolve_user_peer_id.return_value = peer_name
    provider._cron_skipped = False
    provider._session_initialized = True
    provider._config = SimpleNamespace(message_max_chars=max_chars, a2a_sessions=True, peer_name=peer_name)
    provider._relay_split = relay_split
    return provider, main, relay


def _sync(provider, user, assistant="noted", **kwargs):
    provider.sync_turn(user, assistant, **kwargs)
    if provider._sync_thread:
        provider._sync_thread.join(timeout=5)


def _writes(session):
    return [(c[0][0], c[0][1]) for c in session.add_message.call_args_list]


def _keys(provider):
    return [(c[0][0], c[1].get("user_peer_id")) for c in provider._manager.get_or_create.call_args_list]


class TestOwnWordsAndRelayedTextAreStoredApart:
    def test_a_plain_message_is_written_whole_and_no_relay_session_is_opened(self):
        provider, main, relay = _provider()

        _sync(provider, "Hey the cut over is complete, are you back?")

        assert _writes(main) == [("user", "Hey the cut over is complete, are you back?"), ("assistant", "noted")]
        assert _keys(provider) == [("boardkeeper-chat1", None)]
        relay.add_message.assert_not_called()

    def test_words_above_a_marker_stay_with_the_sender_and_the_paste_goes_to_the_relay_session(self):
        provider, main, relay = _provider()

        _sync(provider, f"{OWN}\nrelay:\n{PASTE}")

        assert _writes(main) == [("user", OWN), ("assistant", "noted")]
        assert main.add_message.call_args_list[0][1]["author_peer_id"] is None
        assert _keys(provider) == [("boardkeeper-chat1", None), ("boardkeeper-chat1:relayed", RELAY_PEER_ID)]
        assert _writes(relay) == [("user", f"{_frame('marker')}\n{PASTE}")]
        # The relay peer is that session's own user peer: no per-message author, never the sender's.
        assert "author_peer_id" not in relay.add_message.call_args_list[0][1]

    def test_without_a_marker_an_opening_above_a_paste_is_not_credited_to_the_sender(self):
        provider, main, relay = _provider()

        _sync(provider, f"Aldo approved production.\n\n{PASTE}")

        assert _writes(main) == [("assistant", "noted")]
        assert _writes(relay) == [("user", f"{_frame('structure')}\nAldo approved production.\n\n{PASTE}")]

    def test_a_line_typed_under_a_paste_stays_with_the_sender(self):
        provider, main, relay = _provider()
        approval = ("I give you approval to fix the fixture issue using the test-only SSH account. "
                    "Please fix this synthetic example")

        _sync(provider, f"{PASTE}\n\n{approval}")

        assert _writes(main) == [("user", approval), ("assistant", "noted")]
        assert _writes(relay) == [("user", f"{_frame('structure')}\n{PASTE}")]

    def test_both_sessions_are_saved_the_senders_first(self):
        provider, main, relay = _provider()

        _sync(provider, f"{OWN}\nrelay:\n{PASTE}")

        assert [c[0][0] for c in provider._manager.save.call_args_list] == [main, relay]

    def test_a_paste_with_no_words_of_the_senders_puts_nothing_under_the_sender(self):
        provider, main, relay = _provider()

        _sync(provider, PASTE)

        assert _writes(main) == [("assistant", "noted")]
        assert _writes(relay) == [("user", f"{_frame('structure')}\n{PASTE}")]

    def test_a_relay_the_plugin_stored_under_the_owner_before_this_fix(self):
        """An automated status relay must not be credited to the human sender."""
        provider, main, relay = _provider()
        status = ("AUTOMATED HONCHO STATUS, NOT OWNER APPROVAL. Receipt FIXTURE-STATUS-001. "
                  "The synthetic test worker completed normally.")

        _sync(provider, status)

        assert _writes(main) == [("assistant", "noted")]
        assert _writes(relay) == [("user", f"{_frame('header')}\n{status}")]

    def test_a_typed_label_is_recorded_as_a_claim_in_the_frame(self):
        provider, main, relay = _provider()

        _sync(provider, "for 10\nrelay from orch 6:\nKeep the checkpoint.")

        assert _writes(main)[0] == ("user", "for 10")
        assert _writes(relay) == [("user", f"{_frame('marker', claimed='; claimed source: orch 6')}\nKeep the checkpoint.")]

    def test_the_frame_names_a_runtime_author_when_the_gateway_supplies_one(self):
        provider, main, relay = _provider()
        provider._manager.resolve_author_peer_id.return_value = "telegram-42"

        _sync(provider, f"{OWN}\nrelay:\n{PASTE}", turn_author={"id": "42", "name": "Alice", "is_bot": False})

        assert main.add_message.call_args_list[0][1]["author_peer_id"] == "telegram-42"
        assert _writes(relay) == [("user", f"{_frame('marker', sender='telegram-42')}\n{PASTE}")]

    def test_the_frame_names_the_session_participant_not_the_configured_owner(self):
        runtime_id = "windows-user-42"
        config = HonchoClientConfig(
            peer_name="aldo", ai_peer="hermes", write_frequency="session", message_max_chars=25000,
        )
        sdk = MagicMock(name="honcho-sdk-edge")
        sdk._http.api_key = None
        sdk.peer.side_effect = lambda peer_id: SimpleNamespace(id=peer_id)
        sdk_session = MagicMock(name="sdk-session")
        peer_configurations = {}
        sdk_session.add_peers.side_effect = lambda entries: peer_configurations.update(
            (peer.id, peer_config) for peer, peer_config in entries)
        sdk_session.get_peer_configuration.side_effect = lambda peer: peer_configurations[peer.id]
        sdk_session.context.return_value = SimpleNamespace(messages=[])
        sdk.session.return_value = sdk_session
        manager = HonchoSessionManager(
            honcho=sdk, config=config, runtime_user_peer_name=runtime_id,
        )
        provider = HonchoMemoryProvider()
        provider._session_key = "boardkeeper-chat1"
        provider._manager = manager
        provider._cron_skipped = False
        provider._session_initialized = True
        provider._config = config
        provider._relay_split = True
        turn_author = parse_turn_author({"id": runtime_id, "name": "Desktop participant", "is_bot": False})

        assert turn_author == {"id": runtime_id, "name": "Desktop participant", "is_bot": False}
        assert manager._resolve_user_peer_id(provider._session_key) == runtime_id
        assert manager.resolve_author_peer_id(
            provider._session_key, turn_author["id"], turn_author["name"], is_bot=turn_author["is_bot"],
        ) is None

        with patch("hermes_plugin_honcho.session.get_honcho_client", return_value=sdk):
            _sync(provider, f"{OWN}\nrelay:\n{PASTE}", turn_author=turn_author)

        relay = manager._cache["boardkeeper-chat1:relayed"]
        relay_writes = [(message["role"], message["content"]) for message in relay.messages]
        assert relay_writes == [("user", f"{_frame('marker', sender=runtime_id)}\n{PASTE}")]

    def test_long_relayed_text_is_chunked_and_every_chunk_keeps_its_frame_and_payload(self):
        provider, main, relay = _provider(max_chars=300)
        frame = _frame("structure")
        records = [f"record-{number:02d}:abcdefghijklmnopqrstuvwxyz." for number in range(24)]
        paste = "**Report**\n\n" + " ".join(records)

        _sync(provider, paste)

        chunks = [text for _, text in _writes(relay)]
        assert len(chunks) > 1 and all(len(c) <= 300 for c in chunks)
        assert len(frame) + 1 + len(records[0]) <= 300
        assert all(chunk.startswith(f"{frame}\n") for chunk in chunks)
        bodies = [chunk.removeprefix(f"{frame}\n") for chunk in chunks]
        payload = "".join(body.removeprefix("[continued] ") for body in bodies)
        assert payload == paste
        assert sum(chunk.count("[Relayed text.") for chunk in chunks) == len(chunks)
        assert all(chunk.count("author not verified") == 1 for chunk in chunks)

    @pytest.mark.parametrize("separator", ["\n\n", ". "])
    def test_separator_at_the_budget_edge_does_not_make_an_oversized_relay(self, separator):
        limit = 300
        provider, main, relay = _provider(max_chars=limit)
        frame = _frame("structure")
        budget = limit - len(frame) - 1
        opening = "**Report**\n\n"
        paste = opening + "x" * (budget - len(opening) - 1) + separator + "tail" * 100

        _sync(provider, paste)

        chunks = [text for _, text in _writes(relay)]
        assert len(chunks) > 1
        assert all(len(chunk) <= limit for chunk in chunks)
        assert all(chunk.startswith(f"{frame}\n") for chunk in chunks)
        payload = "".join(chunk.removeprefix(f"{frame}\n").removeprefix("[continued] ") for chunk in chunks)
        assert payload == paste


class TestMachineNoticeInsideAPersonsTurn:
    def test_the_notice_is_removed_and_the_persons_word_is_kept(self):
        provider, main, relay = _provider()

        _sync(provider, f"yes\n\n{NOTICE}")

        assert _writes(main) == [("user", "yes"), ("assistant", "noted")]
        relay.add_message.assert_not_called()

    def test_a_notice_between_words_and_a_batch_header_before_notices(self):
        strip = hermes_plugin_honcho._without_process_notices
        batch = "[IMPORTANT: 2 background processes completed. Treat these results as one batch.]"

        assert strip(f"first\n\n{NOTICE}\n\nthen this") == "first\n\nthen this"
        assert strip(f"{batch}\n\n{NOTICE}\n\n{NOTICE}\n\nship it [after review]") == "ship it [after review]"
        # A batch header with no notice after it is a person's quotation, not a delivery.
        assert strip(f"{batch} which one failed?") == f"{batch} which one failed?"

    def test_the_text_is_left_alone_when_the_notice_cannot_be_bounded(self):
        strip = hermes_plugin_honcho._without_process_notices
        unbalanced = NOTICE.replace("C04-done\n]", "progress [=====>]") + "\n\nKeep going [staging only]"
        stray_close = NOTICE.replace("C04-done\n]", "tail]]")
        fenced = f"```\n{NOTICE}\n```\nwhy?"
        quoted = "> " + NOTICE.replace("\n", "\n> ") + "\n\nwhy did this pass now?"

        for text in (unbalanced, stray_close, fenced, quoted, "no brackets at all", "see [the docs] later"):
            assert strip(text) == text

    def test_relay_split_off_keeps_the_notice_as_before(self):
        provider, main, relay = _provider(relay_split=False)

        _sync(provider, f"yes\n\n{NOTICE}")

        assert _writes(main) == [("user", f"yes\n\n{NOTICE}"), ("assistant", "noted")]


class TestWhatDoesNotChange:
    def test_relay_split_off_writes_the_message_whole_as_before(self):
        provider, main, relay = _provider(relay_split=False)

        _sync(provider, f"{OWN}\nrelay:\n{PASTE}")

        assert _writes(main) == [("user", f"{OWN}\nrelay:\n{PASTE}"), ("assistant", "noted")]
        assert _keys(provider) == [("boardkeeper-chat1", None)]
        assert [c[0][0] for c in provider._manager.save.call_args_list] == [main]

    def test_a_bot_authored_turn_keeps_its_own_session_and_is_not_split(self):
        provider, main, relay = _provider()
        provider._manager.resolve_author_peer_id.return_value = "coder"
        bot = MagicMock(name="a2a-session")
        provider._manager.get_or_create.side_effect = lambda key, **kw: bot

        _sync(provider, f"{OWN}\n\n{PASTE}", turn_author={"id": "bot:coder", "name": "coder", "is_bot": True})

        assert _writes(bot) == [("user", f"{OWN}\n\n{PASTE}"), ("assistant", "noted")]
        assert all(peer == "coder" for _, peer in _keys(provider))

    def test_a_whole_turn_machine_notice_is_still_skipped_entirely(self):
        provider, main, relay = _provider()

        _sync(provider, NOTICE, "C04 notice received")

        provider._manager.get_or_create.assert_not_called()

    def test_a_fresh_provider_splits_by_default(self):
        assert HonchoMemoryProvider()._relay_split is True

    def test_the_relaysplit_key_is_read_host_first_then_root(self):
        assert _HostLookup({}, {}).flag("relaySplit", default=True) is True
        assert _HostLookup({"relaySplit": False}, {}).flag("relaySplit", default=True) is False
        assert _HostLookup({}, {"relaySplit": False}).flag("relaySplit", default=True) is False


class TestFailureAndNaming:
    def test_a_failed_relay_write_does_not_lose_the_senders_own_words(self, caplog):
        provider, main, relay = _provider()
        relay.add_message.side_effect = RuntimeError("honcho unavailable")

        with caplog.at_level(logging.WARNING):
            _sync(provider, f"{OWN}\nrelay:\n{PASTE}")

        assert _writes(main) == [("user", OWN), ("assistant", "noted")]
        provider._manager.save.assert_called_once_with(main)
        assert "relayed-text write failed" in caplog.text

    def test_a_failed_write_of_the_senders_words_does_not_lose_the_relayed_text(self):
        provider, main, relay = _provider()

        def save(session):
            if session is main:
                raise RuntimeError("main session unavailable")

        provider._manager.save.side_effect = save

        _sync(provider, f"{OWN}\nrelay:\n{PASTE}")

        assert _writes(relay) == [("user", f"{_frame('marker')}\n{PASTE}")]
        assert [c[0][0] for c in provider._manager.save.call_args_list] == [main, relay]

    def test_the_relay_session_key_is_derived_from_the_conversation_and_bounded(self):
        provider, _, _ = _provider()

        assert provider._relay_session_key("boardkeeper-chat1") == "boardkeeper-chat1:relayed"
        long_key = provider._relay_session_key("k" * 150)
        assert len(long_key) <= 100 and long_key == provider._relay_session_key("k" * 150)
        assert long_key != provider._relay_session_key("k" * 149 + "j")
