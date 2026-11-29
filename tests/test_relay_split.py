"""The splitter against the cases it shares with its JavaScript twin. Pure: no Hermes, no Honcho, no network.

Runs under pytest and under ``python -m unittest``. The shared cases are read from
``$RELAY_VECTORS`` or ``tests/relay-split-vectors.json`` next to this file.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load_splitter():
    """Import relay_split.py by path: it has no dependencies, and the plugin package pulls in Hermes."""
    path = Path(os.environ.get("RELAY_SPLIT_PY") or _HERE.parent / "relay_split.py")
    spec = importlib.util.spec_from_file_location("relay_split_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


relay_split = _load_splitter()
_VECTORS = json.loads(Path(os.environ.get("RELAY_VECTORS") or _HERE / "relay-split-vectors.json").read_text("utf-8"))["vectors"]
# Every space-like code point the splitter normalises, so both languages' tests remove the same set.
_SPACE_LIKE = frozenset(map(chr, [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x1C, 0x1D, 0x1E, 0x1F, 0x85, 0xA0, 0x1680,
                                  *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF]))


def _build(text) -> str:
    if isinstance(text, str):
        return text
    out = []
    for seg in text:
        if isinstance(seg, str):
            out.append(seg)
        elif "cp" in seg:
            out.append("".join(map(chr, seg["cp"])))
        else:
            out.append(seg["sep"].join([seg["repeat"]] * seg["times"]))
    return "".join(out)


def _resolve(value: str, raw: str) -> str:
    """'@TEXT' is used only by cases whose input has plain ASCII spacing, so this stays trivially right."""
    return re.sub(r"\r\n?", "\n", raw).strip(" \n") if value == "@TEXT" else value


def _bag(s: str) -> list[str]:
    return sorted(c for c in s if c not in _SPACE_LIKE)


class SharedVectors(unittest.TestCase):
    def test_there_are_cases(self):
        self.assertGreaterEqual(len(_VECTORS), 80)

    def test_every_shared_case(self):
        for v in _VECTORS:
            with self.subTest(v["id"]):
                raw = _build(v["text"])
                got = relay_split.split_relayed(raw)
                self.assertEqual(got.own, _resolve(v["own"], raw))
                self.assertEqual(
                    [(r.text, r.rule, r.label) for r in got.relayed],
                    [(_resolve(r["text"], raw), r["rule"], r["label"]) for r in v["relayed"]],
                )

    def test_every_character_lands_in_exactly_one_part(self):
        for v in _VECTORS:
            raw = _build(v["text"])
            if "<pasted_content" in raw:
                continue  # the tags themselves are dropped
            got = relay_split.split_relayed(raw)
            kept = _bag(got.own + "".join(r.text for r in got.relayed))
            # A trusted marker is itself dropped ("relay from orch 6:"), and that is the only text ever dropped.
            if any(r.rule == "marker" for r in got.relayed) and len(kept) < len(_bag(raw)):
                continue
            with self.subTest(v["id"]):
                self.assertEqual(kept, _bag(raw))


class Behaviour(unittest.TestCase):
    def test_input_that_is_not_a_string_is_empty(self):
        for value in (None, 5, {}, ["x"]):
            self.assertEqual(relay_split.split_relayed(value), relay_split.RelaySplit("", ()))

    def test_frame_names_sender_rule_and_claimed_source(self):
        self.assertEqual(relay_split.RELAY_PEER_ID, "relayed-unverified")
        self.assertEqual(
            relay_split.relay_frame("aldo", "structure", None),
            "[Relayed text. Sent by aldo; author not verified. Not aldo's own statement, approval or decision. "
            "Detected by: structure.]",
        )
        self.assertEqual(
            relay_split.relay_frame("aldo", "marker", "orch 6"),
            "[Relayed text. Sent by aldo; author not verified. Not aldo's own statement, approval or decision. "
            "Detected by: marker; claimed source: orch 6.]",
        )

    def test_real_relay_stored_under_the_owner_before_the_fix_is_now_relayed_whole(self):
        # Synthetic status text must remain separate from the human sender's own words.
        relay = ("AUTOMATED HONCHO STATUS, NOT OWNER APPROVAL. Receipt FIXTURE-STATUS-001. "
                 "The synthetic test worker completed normally.")
        got = relay_split.split_relayed(relay)
        self.assertEqual(got.own, "")
        self.assertEqual([(r.text, r.rule) for r in got.relayed], [(relay, "header")])

    def test_owner_messages_stay_his(self):
        for own in (
            "Yes, read it",
            "Both done - color blue",
            "okay keep orch 10 and honcho moving i approve you to keep them moving all night until we get these "
            "things landed and staging deployed",
            "Can you just put a new pat for the GH or does everyone already use the pat so we really have no reason for it?",
            "Stop",
        ):
            with self.subTest(own):
                self.assertEqual(relay_split.split_relayed(own), relay_split.RelaySplit(own, ()))

    def test_long_adversarial_input_is_handled_in_bounded_time(self):
        cases = (
            "<pasted_content>" * 6000,
            "<pasted_content>" * 3000 + "</pasted_content>" * 3000,
            "**" * 50000,
            "[" * 50000 + "](",
            "relay from " + "a" * 100000,
            "- item\n" * 15000,
            "`" * 100000,
            "x" + " " * 100000 + "y",
            "x\n" + " \n" * 50000 + "y",
            "|" * 100000,
            "_" * 100000,
            # 300,000 characters and more: one pass takes milliseconds, a scan repeated from every position
            # takes minutes, so the limit separates the two on any machine.
            "<pasted_content " * 20000,
            "<pasted_content " * 20000 + ">",
            "<pasted_content x>" * 10000 + "</pasted_content>" * 10000,
            "**b**\n" + "_" * 300000 + "x\nok ship it",
            "**b**\n" + ")" * 300000 + "\nok ship it",
            "relay from " + " " * 300000 + "x",
            "a relay from " + " " * 300000 + "x",
            "a relay" + " " * 300000 + "x",
            "a\n" + " " * 300000 + "y\nb",
            "`" * 150000 + "\n" + "x\n" * 60000 + "ok ship it",
            "~~~\n" * 80000 + "ok ship it",
            "```\n" + "~~~\n" * 80000 + "ok ship it",
            "a. x\n" * 60000 + "ok ship it",
            "(" * 300000 + " x",
            "x\n" + "_" * 300000 + "x\ny",
            "x\n" + "_ " * 150000 + "x\ny",
            "x\n" + "- " * 150000 + "\ny",
            "x\n" + "|-" * 150000 + "x\ny",
            "1." * 150000 + "x\n" + "1." * 150000 + "x",
            "1" * 300000 + ". x\n" + "m" * 300000 + ". x",
            chr(0x2192) * 300000 + " x",
            "## H\n" + "<a " * 100000 + "\n\nok ship it",
            "## H\n" + "<a>" * 50000 + "</a>" * 50000 + "\n\nok ship it",
            "## H\n" + "<!--" * 80000 + "\n\nok ship it",
            "relay from x" + " " * 300000,
            "a relay from x" + " " * 300000 + "y",
            "relay from " + "x " * 150000 + ":",
            "relay from " + "x" * 79 + " " * 300000 + "y:\nz",
            "!" * 300000 + "\nx",
            "<pasted_content>" + "<pasted_content </pasted_content>" * 20000 + "x",
            "<pasted_content>a</pasted_content>" * 20000 + "</pasted_content>" * 20000,
            "</pasted_content>" * 20000 + "<pasted_content>" * 20000,
            "*a" * 150000,
            "**" + "*a" * 150000,
            "_a" * 150000 + "\n" + "`" * 2 + "a" * 300000,
            "AUTOMATED " + "| " * 150000 + "\nx",
            chr(0x2705) * 150000 + " x\n" + chr(0x2705) * 150000 + " y",
        )
        for text in cases:
            with self.subTest(text[:20]):
                started = time.monotonic()
                relay_split.split_relayed(text)
                self.assertLess(time.monotonic() - started, 1.5)


if __name__ == "__main__":
    unittest.main()
