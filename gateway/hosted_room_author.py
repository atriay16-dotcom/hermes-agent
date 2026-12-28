"""Who a group-chat (hosted room) member turn is written by, for the memory author guard.

Round 0 of a Discussion answers the person's message. Every later round exists because a member cited a peer, or
because the person pressed Continue; its prompt holds only what members wrote, so neither is the person's own words.
Read from the admitted row, never stored in it: rows an earlier version queued are covered, and their identity stays.
"""
import json

# No id: a memory provider files a bot's turn under its author's id, and the round does not name one member.
_MEMBER = {'id': None, 'name': 'Group chat member', 'is_bot': True}


def room_row_author(row):
    """The bot author of a member turn this gateway's own room submitted, else None: a person's round, a turn that
    is not a Discussion's, or a row of another kind. A room row whose turn cannot be read is not a person's."""
    request_id = str(row.get('request_id') or '')
    if not request_id.startswith('hosted:'):
        return None
    from gateway.hosted_room_discussion import turn_round
    try:
        round_index = turn_round(json.loads(request_id[len('hosted:'):])[0]['turn_id'])
    except (ValueError, TypeError, KeyError, IndexError):
        return dict(_MEMBER)
    return dict(_MEMBER) if round_index else None


def room_dispatch_author(settings):
    """The bot author of a turn another gateway's room dispatched here, else None. The dispatch does not say who
    started the round; like a forwarded turn (``session_a2a.forward_author``) it is its peer's, not the local owner's."""
    return dict(_MEMBER) if isinstance((settings or {}).get('room_dispatch'), dict) else None
