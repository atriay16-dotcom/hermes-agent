"""Split a message a person sent into the part they wrote and the part they relayed.

People paste agent hand-offs into a chat. Stored whole under the sender, an agent's report is later
remembered as the sender's own statement. The relayed part is stored under a separate, non-human peer
instead.

Principle: once a message shows any sign of relayed text, nothing in it is credited to the sender by
position alone. The sender keeps only (a) what stands before an explicit ``relay:`` marker, (b) what
stands outside host-supplied paste tags, and (c) one last line that looks typed. An unknown author is
acceptable; a fabricated owner statement is not.

The JavaScript twin is relay-split.mjs in the Claude Code plugin wrapper. Both must return identical
results for vectors/relay-split-vectors.json. To keep them identical: every space-like character is
normalised to a space or a newline first; patterns then use explicit ASCII classes only (no whitespace,
digit or word shorthands, no IGNORECASE, no MULTILINE); lengths are Unicode code points; and no pattern
can rescan a long line from every position.

Special characters are named by code point, so none sits invisibly in this file.
"""

from __future__ import annotations

import re
from typing import NamedTuple, Optional

#: Peer that holds relayed text. Not a person; its text is never credited to the sender.
RELAY_PEER_ID = "relayed-unverified"

_TYPED_MAX = 400  # longest text above the word ``relay`` that can still count as typed by the sender
_TAIL_MAX = 200  # longest last line that can still count as typed by the sender
_WEAK_MIN_TOTAL = 400  # bullet or numbered lists count only in a message this long
_LONG_MIN_TOTAL = 1200  # with _LONG_MIN_PARAS: plain prose this long is treated as pasted
_LONG_MIN_PARAS = 3
_HEADER_MIN = 12  # shortest all-capitals opening that can be a relay header


def _chars(*code_points: int) -> str:
    return "".join(re.escape(chr(c)) for c in code_points)


def _span(first: int, last: int) -> str:
    return f"{re.escape(chr(first))}-{re.escape(chr(last))}"


# Line separators other than LF become LF; space-like characters other than space and tab become a space.
_LINE_BREAK_RE = re.compile("\r\n?|[" + _chars(0x0B, 0x0C) + _span(0x1C, 0x1E) + _chars(0x85, 0x2028, 0x2029) + "]")
_OTHER_SPACE_RE = re.compile(
    "[" + _chars(0x1F, 0xA0, 0x1680) + _span(0x2000, 0x200A) + _chars(0x202F, 0x205F, 0x3000, 0xFEFF) + "]")
_DASHES = _chars(0x2014, 0x2013)  # em dash, en dash

_PASTE_OPEN = "<pasted_content"
_PASTE_CLOSE = "</pasted_content>"
# Both are matched against an ASCII-lower-cased copy of one line. Group 1 is the keyword, group 2 the label.
# A label is 1 to 80 characters with no colon; it starts and ends on a character that is not a space
# or tab, so the spaces allowed before the colon are not counted in it and are scanned only once.
_LABEL = r"([^:\n \t](?:[^:\n]{0,78}[^:\n \t])?)"
_MARKER_TAIL = r"(?:[ \t]+from(?:[ \t]+" + _LABEL + r")?[ \t]*:|[ \t]*:)"
_MARKER_LINE_RE = re.compile(  # used with match(): anchored at the line start
    r"[ \t]*(relay(?:ed)?|hand[- ]?off|forwarded|fwd|pasted)" + _MARKER_TAIL)
# Mid-line, on the first line only, and only the word "relay": the sender's words, then the paste.
_MARKER_INLINE_RE = re.compile(r"[ \t](relay(?:ed)?)" + _MARKER_TAIL)
# The opening run of a relay header: any printable ASCII character other than a lower-case letter
# (space to backtick, and { | } ~), or an em or en dash. Used with match().
_HEADER_CAPS_RUN_RE = re.compile("[" + _span(0x20, 0x60) + _span(0x7B, 0x7E) + _DASHES + "]*")
_HEADER_KEYWORD_RE = re.compile(r"(?:^|[^A-Z0-9])(?:AUTOMATED|RELAY|HANDBACK|HANDOFF|HAND-OFF)(?:[^A-Z0-9]|$)")
_HEADER_LITERALS = ("BK acting with Aldo's authorization", "[Subagent hand-back]")
_OOB_WRAPPER = "[OUT-OF-BAND USER MESSAGE"

# The line patterns below are used with match(), which anchors them at the start of the line.
_HEADING_RE = re.compile(r"[ \t]{0,3}#{1,6}[ \t]+[^ \t]")
# A rule or the underline of a heading: three or more of one of - = _ * alone on a line, spaced or not.
_RULE_RE = re.compile(r"[ \t]*([-=_*])(?:[ \t]*\1){2,}[ \t]*\Z")
_TABLE_RE = re.compile(r"[ \t]*\|.*\|[ \t]*\Z")
_TABLE_RULE_CHARS_RE = re.compile(r"[ \t|:-]*\Z")  # with a pipe and three dashes: the rule under a table's header row
# A plain fence line: up to three spaces, the fence run (group 1), then whatever follows it (group 2).
_FENCE_LINE_RE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)\Z")
_LINK_MARK = "]("  # a Markdown link: [text](target)
# Bold, strikethrough and inline code are a mark that occurs twice with at least one character
# between the two. Other emphasis may sit between them (**Aldo *approved* it**), and they need not
# share a line.
_PAIRED_MARKS = ("**", "__", "~~", "`")
# A list item starts with a Markdown bullet (- * +), with a symbol, or with an ordinal.
# Symbols are listed by code point, the same in both implementations, and hold no letter of any
# script and no plain digit: section sign, middle dot, right guillemet; hyphens and dashes (U+2010
# to U+2015); dagger to hyphenation point (U+2020 to U+2027: bullets, the ellipsis); hyphen bullet
# and the two sideways bullets; arrows, shapes, circled numbers and letters, dingbats (U+2190 to
# U+2BFF); emoji (U+1F000 to U+1FAFF); and the marks that follow an emoji.
_SYMBOLS = (_chars(0xA7, 0xB7, 0xBB) + _span(0x2010, 0x2015) + _span(0x2020, 0x2027) + _chars(0x2043, 0x204C, 0x204D)
            + _span(0x2190, 0x2BFF) + _span(0x1F000, 0x1FAFF) + _chars(0xFE0F, 0x200D, 0x20E3))
_KEYCAP = "[0-9]" + _chars(0xFE0F) + "?" + _chars(0x20E3)  # a digit drawn as a key
_BULLET_RE = re.compile(r"[ \t]*(?:[-*+]|[" + _SYMBOLS + r"]{1,8}|" + _KEYCAP + r")[ \t]+[^ \t]")
# An ordinal: digits of any count, one letter, or a well-formed roman numeral; then "." or ")";
# with or without an opening bracket.
_ROMAN = (r"(?=[ivxlcdmIVXLCDM])[mM]{0,3}(?:[cC][mM]|[cC][dD]|[dD]?[cC]{0,3})"
          r"(?:[xX][cC]|[xX][lL]|[lL]?[xX]{0,3})(?:[iI][xX]|[iI][vV]|[vV]?[iI]{0,3})")
_ORDINAL_RE = re.compile(r"[ \t]*\(?(?:[0-9]+|[A-Za-z]|" + _ROMAN + r")[.)][ \t]+[^ \t]")
# Section numbering ("2.1 Scope", "2.1. Scope"). Counted with list lines when a message is tested
# for lists, but not held against typed text: a person's line may start with "3.5 hours".
_DOTTED_NUMBER_RE = re.compile(r"[ \t]*[0-9]+(?:\.[0-9]+)+[.)]?[ \t]+[^ \t]")
_PARA_BREAK_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")
# The opening tag of an HTML element that shows what follows as part of it until it is closed,
# read from an ASCII-lower-cased copy. Used with search().
_BLOCK_TAGS = ("pre|script|style|textarea|details|summary|table|tr|td|th|blockquote|div|ul|ol|li|dl|section|article"
               "|aside|figure|center|form|fieldset|nav|header|footer|main")
_BLOCK_TAG_RE = re.compile("<(?:" + _BLOCK_TAGS + r")(?=[ \t\n>/])")

# Text typed by the sender ("ok ship it", "that's from gpt"). Agents end their messages on
# punctuation, a list item, a key: value line, a quotation or a path.
_STRUCTURE_CHARS_RE = re.compile(r"[:/\\|*_`#>\[\]{}<~]")  # never in typed text
# A typed last line is plain: no quotation, nothing outside ASCII (typographic quotes and dashes,
# emoji, symbols), and it starts at the margin with a letter.
_TAIL_FORBIDDEN_RE = re.compile('"|[^' + _span(0x00, 0x7F) + "]")
_TAIL_START_RE = re.compile("[A-Za-z]")  # used with match()
_CLOSERS = "'\")] \t"  # ignored at the end of text when its last character is tested
_ENDS_ABOVE_MARKER = ".!;,"  # a closing question mark is the sender's own above a marker
_ENDS_TAIL = ".!?;,"
_LOWERCASE_RE = re.compile("[a-z]")
_UPPERCASE_RE = re.compile("[A-Z]")
_UPPER_ASCII = {code: code + 32 for code in range(ord("A"), ord("Z") + 1)}


class Relayed(NamedTuple):
    text: str
    rule: str  # "paste-tag" | "marker" | "header" | "structure" | "long-multipara"
    label: Optional[str]  # a source the sender typed, recorded as a claim only


class RelaySplit(NamedTuple):
    own: str
    relayed: tuple[Relayed, ...]


def _trim(s: str) -> str:
    """Strip spaces, tabs and newlines. After normalising, no other space-like character is left."""
    return s.strip(" \t\n")


def _strong_line(line: str) -> bool:
    """Agent formatting that shows on one line. Bold, strikethrough and inline code are tested on the whole
    text: ``_has_paired_mark``."""
    return bool(_HEADING_RE.match(line) or _RULE_RE.match(line) or _TABLE_RE.match(line)
                or ("|" in line and "---" in line and _TABLE_RULE_CHARS_RE.match(line))
                or "```" in line or "~~~" in line or _LINK_MARK in line)


def _has_paired_mark(text: str) -> bool:
    """True when ``**``, ``__``, ``~~`` or a backtick occurs twice in ``text`` with at least one character
    between the two."""
    for mark in _PAIRED_MARKS:
        first = text.find(mark)
        if first >= 0 and text.find(mark, first + len(mark) + 1) >= 0:
            return True
    return False


def _list_line(line: str) -> bool:
    return bool(_BULLET_RE.match(line) or _ORDINAL_RE.match(line))


def _ends_with_any(s: str, chars: str) -> bool:
    return bool(s) and s[-1] in chars


def _typed_text(text: str, above_marker: bool) -> bool:
    """Text that reads as typed by the sender: short, plain, and not ending the way agent prose ends.

    Above the word ``relay`` (``above_marker``) a closing question mark, quotation marks and characters
    outside ASCII are the sender's own: phone keyboards produce typographic quotes and dashes, and people
    write in other scripts. Only a longer text in capitals alone is refused there: that is how machine
    text is written, while "OK" or "YES" is a person's.

    A last line under relayed text is held to more, because agents write all of the above too: it needs
    a lower-case letter, and the line (``text``, as it stands, indentation included) must start at the
    margin with a letter and be plain ASCII."""
    t = _trim(text)
    if not t or len(t) > (_TYPED_MAX if above_marker else _TAIL_MAX) or _STRUCTURE_CHARS_RE.search(t):
        return False
    if any(_strong_line(line) or _list_line(line) for line in t.split("\n")):
        return False
    end = t.rstrip(_CLOSERS)
    lower = bool(_LOWERCASE_RE.search(t))
    if above_marker:
        if not lower and _UPPERCASE_RE.search(t) and len(t) >= _HEADER_MIN:
            return False
        return not _ends_with_any(end, _ENDS_ABOVE_MARKER)
    return (lower and bool(_TAIL_START_RE.match(text)) and not _TAIL_FORBIDDEN_RE.search(t)
            and not _ends_with_any(end, _ENDS_TAIL))


def _may_end_inside_fence(lines: list[str]) -> bool:
    """True when ``lines`` may end inside a code fence. A fence is opened by a plain fence line and closed
    only by a plain line of the same character, at least as long, with nothing after it. A line that can
    be read two ways counts as an open fence: a fence run that is not a plain opener (mid-line, indented
    deeper, or backticks followed by more backticks), or the open fence's own run on a line that is not a
    plain closer."""
    open_run = ""  # the run that opened the current fence; "" outside a fence
    for line in lines:
        m = _FENCE_LINE_RE.match(line)
        if not open_run:
            if "```" not in line and "~~~" not in line:
                continue
            if not m or (m.group(1)[0] == "`" and "`" in m.group(2)):
                return True
            open_run = m.group(1)
        elif open_run in line:
            if not m or m.group(1)[0] != open_run[0] or _trim(m.group(2)):
                return True
            open_run = ""
    return open_run != ""


def _holds_html_block(text: str) -> bool:
    """True when ``text`` holds an HTML comment opener or the opening tag of a block element, closed or
    not. Such a block does not end at a blank line (``<pre>``, ``<!--``) or still shows what follows as
    part of it (``<details>``, ``<div>``). Whether it was closed is not judged: a closing tag can sit
    inside an attribute, a comment or a code sample, and telling those apart takes an HTML parser."""
    return "<!--" in text or bool(_BLOCK_TAG_RE.search(text.translate(_UPPER_ASCII)))


def _take_typed_tail(rest: str) -> tuple[str, str]:
    """(relayed text, typed last line). The tail is "" when the last line is not the sender's."""
    nl = rest.rfind("\n")
    if nl < 0:
        return rest, ""
    above, last = rest[:nl], rest[nl + 1:]
    head = _trim(above)
    if not head or not _typed_text(last, False):
        return rest, ""
    # It must be a paragraph of its own: a blank line above it, or the closing line of a code fence.
    # In Markdown a line directly under another line belongs to the block that line is in: a list
    # item, a quotation, a table, the paragraph under a heading.
    lines = above.split("\n")
    prev = lines[-1]
    fence = _FENCE_LINE_RE.match(prev)
    if _trim(prev) and not (fence is not None and not _trim(fence.group(2))):
        return rest, ""
    if _may_end_inside_fence(lines) or _holds_html_block(above):
        return rest, ""
    return head, _trim(last)


def _paragraph_count(body: str) -> int:
    return sum(1 for p in _PARA_BREAK_RE.split(body) if _trim(p))


def _is_relay_header(body: str) -> bool:
    head = body
    if head.startswith(_OOB_WRAPPER):
        close = head.find("]")
        if close < 0:
            return False
        head = _trim(head[close + 1:])
    if head.startswith(_HEADER_LITERALS):
        return True
    m = _HEADER_CAPS_RUN_RE.match(head)
    run = _trim(m.group(0) if m else "")
    return len(run) >= _HEADER_MIN and bool(_HEADER_KEYWORD_RE.search(run))


def _opener_finder(text: str):
    """Find paste-tag openers left to right: ``<pasted_content>`` or ``<pasted_content`` + space, tab or
    newline + attributes + ``>``. Each call starts at or after the previous one, and once no ``>`` is
    left the search ends for good, so the message is walked a bounded number of times."""
    no_closer_left = False

    def find(start: int) -> Optional[tuple[int, int]]:
        nonlocal no_closer_left
        at = start
        while not no_closer_left:
            at = text.find(_PASTE_OPEN, at)
            if at < 0:
                return None
            after = at + len(_PASTE_OPEN)
            nxt = text[after:after + 1]
            if nxt == ">":
                return at, after + 1
            if nxt in (" ", "\t", "\n"):
                gt = text.find(">", after)
                if gt >= 0:
                    return at, gt + 1
                no_closer_left = True
                return None
            at = after
        return None

    return find


def _take_paste_tags(text: str, relayed: list[Relayed]) -> str:
    """Remove paste-tag blocks, nesting included, and return what stood outside them. An opener that is
    never closed takes everything after it: pasted material must not fall back to the sender.

    The text is read strictly left to right. ``pos`` is how far it has been read; ``opener`` and ``closer``
    are the next opening and closing tag at or after ``pos``. Each is looked up again as soon as ``pos``
    has passed it, and never used otherwise. So a closing tag that an opener swallowed as part of its own
    tag (an opener runs to the next ">") is never counted, and each tag is found once."""
    next_opener = _opener_finder(text)
    out: list[str] = []
    pos = depth = inner_start = 0
    opener = next_opener(0)
    closer = text.find(_PASTE_CLOSE)

    def take(inner: str) -> None:
        if inner:
            relayed.append(Relayed(inner, "paste-tag", None))
        out.append("\n\n")

    while True:
        if opener is not None and opener[0] < pos:
            opener = next_opener(pos)
        if 0 <= closer < pos:
            closer = text.find(_PASTE_CLOSE, pos)
        if depth == 0:
            # Outside a block a closing tag means nothing; only an opener matters.
            if opener is None:
                out.append(text[pos:])
                return "".join(out)
            out.append(text[pos:opener[0]])
            depth = 1
            pos = inner_start = opener[1]
        elif closer < 0:
            take(_trim(text[inner_start:]))
            return "".join(out)
        elif opener is not None and opener[0] < closer:
            depth += 1
            pos = opener[1]
        else:
            depth -= 1
            if depth == 0:
                take(_trim(text[inner_start:closer]))
            pos = closer + len(_PASTE_CLOSE)


def _find_marker(body: str) -> Optional[tuple[int, int, Optional[str], bool]]:
    """(start, end, label, senders) of the first explicit marker: at the start of any line, or after a
    space on the first line. The label is read from the original text. ``senders`` is True for the word
    "relay", the sender's own word for this; the other keywords also occur as labels inside agent text."""
    lower = body.translate(_UPPER_ASCII)
    offset = 0
    for i, line in enumerate(lower.split("\n")):
        m = _MARKER_LINE_RE.match(line)
        if not m and i == 0:
            m = _MARKER_INLINE_RE.search(line)
        if m:
            label = _trim(body[offset + m.start(2):offset + m.end(2)]) if m.group(2) is not None else ""
            return offset + m.start(), offset + m.end(), label or None, m.group(1).startswith("relay")
        offset += len(line) + 1
    return None


def split_relayed(text: Optional[str]) -> RelaySplit:
    """The sender's own words and the relayed parts of ``text``."""
    relayed: list[Relayed] = []
    norm = _OTHER_SPACE_RE.sub(" ", _LINE_BREAK_RE.sub("\n", text if isinstance(text, str) else ""))

    # 1. Paste tags: exact, when the host supplies them.
    body = _trim(_take_paste_tags(norm, relayed))
    if not body:
        return RelaySplit("", tuple(relayed))

    # 2. Signs of relayed text anywhere in what is left.
    lines = body.split("\n")
    total = len(body)
    header = _is_relay_header(body)
    strong = any(_strong_line(line) for line in lines) or _has_paired_mark(body)
    weak = (sum(1 for line in lines if _list_line(line) or _DOTTED_NUMBER_RE.match(line)) >= 2
            and total >= _WEAK_MIN_TOTAL)
    long_ = _paragraph_count(body) >= _LONG_MIN_PARAS and total >= _LONG_MIN_TOTAL
    base: Optional[str] = ("header" if header else "structure" if strong or weak
                           else "long-multipara" if long_ else None)

    # 3. An explicit marker: what follows it is relayed. What precedes it is the sender's only above
    #    the word "relay", when it reads as typed and is not itself a relay header. Otherwise the
    #    marker sits inside pasted text and the whole message is relayed.
    marker = _find_marker(body)
    marker_inside = False
    if marker:
        start, end, label, senders = marker
        before, after = _trim(body[:start]), _trim(body[end:])
        if after and (not before or (senders and not header and _typed_text(before, True))):
            relayed.append(Relayed(after, "marker", label))
            return RelaySplit(before, tuple(relayed))
        if after:
            marker_inside = True
            base = base or "marker"

    # 4. No sign of relayed text: the whole message is the sender's.
    if base is None:
        return RelaySplit(body, tuple(relayed))

    # 5. Relayed. Only a typed last line stays with the sender, and never one that follows a marker.
    rest, tail = (body, "") if marker_inside else _take_typed_tail(body)
    relayed.append(Relayed(rest, base, None))
    return RelaySplit(tail, tuple(relayed))


def relay_frame(sender: str, rule: str, label: Optional[str]) -> str:
    """The line stored in front of relayed text, so a reader of raw storage sees what it is."""
    claimed = f"; claimed source: {label}" if label else ""
    return (f"[Relayed text. Sent by {sender}; author not verified. Not {sender}'s own statement, "
            f"approval or decision. Detected by: {rule}{claimed}.]")


def render_relay_chunks(part: Relayed, sender: str, limit: int) -> tuple[str, ...]:
    """Render ``part`` within ``limit``, repeating its authorship frame on every message.

    Payload pieces are literal slices: after removing the frame and continuation markers, their
    concatenation is exactly ``part.text``. A budget that cannot hold the frame, continuation marker
    and payload fails closed instead of producing an unframed message.
    """
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("messageMaxChars is too small for a framed relayed message")
    leader = f"{relay_frame(sender, part.rule, part.label)}\n"
    first_budget = limit - len(leader)
    if first_budget <= 0:
        raise ValueError("messageMaxChars is too small for a framed relayed message")
    if len(part.text) <= first_budget:
        return (leader + part.text,)

    continued = "[continued] "
    later_budget = first_budget - len(continued)
    if later_budget <= 0:
        raise ValueError("messageMaxChars is too small for a framed relayed message")

    chunks = []
    rest, first = part.text, True
    while rest:
        budget = first_budget if first else later_budget
        if len(rest) <= budget:
            piece, rest = rest, ""
        else:
            for separator in ("\n\n", ". ", " "):
                at = rest.rfind(separator, 0, budget)
                cut = at + len(separator)
                if at >= 0 and cut >= budget * 0.3:
                    break
            else:
                cut = budget
            piece, rest = rest[:cut], rest[cut:]
        chunks.append(leader + ("" if first else continued) + piece)
        first = False
    return tuple(chunks)
