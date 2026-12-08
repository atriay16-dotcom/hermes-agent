"""Known bot authors cannot create durable skill state or pending approvals."""

import json
from contextlib import contextmanager

import pytest

from agent.turn_author import bound_turn_author
from tests.tools.test_skill_manager_tool import VALID_SKILL_CONTENT, _skill_dir
from tools.skill_manager_tool import apply_skill_pending, skill_manage
from tools.registry import registry
from tools.skill_provenance import (
    BACKGROUND_REVIEW,
    reset_current_write_origin,
    set_current_write_origin,
)


BOT = {"id": "bot:reviewer", "name": "Reviewer", "is_bot": True}
HUMAN = {"id": "owner", "name": "Owner", "is_bot": False}


@contextmanager
def _origin(value):
    token = set_current_write_origin(value)
    try:
        yield
    finally:
        reset_current_write_origin(token)


@pytest.fixture
def skill_home(tmp_path, monkeypatch):
    config = {"skills": {"guard_agent_created": False, "write_approval": False}}
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    root = tmp_path / "skills"
    root.mkdir()
    with _skill_dir(root):
        yield root, config


def _call(**kwargs):
    return json.loads(skill_manage(**kwargs))


def _seed():
    with bound_turn_author(HUMAN):
        result = _call(action="create", name="test-skill", content=VALID_SKILL_CONTENT)
    assert result["success"] is True, result


@pytest.mark.parametrize("origin", ["foreground", BACKGROUND_REVIEW])
@pytest.mark.parametrize("write_approval", [False, True])
@pytest.mark.parametrize("mutation", ["create", "patch", "delete", "operations"])
def test_known_bot_refuses_every_skill_mutation_before_write_or_staging(
        skill_home, origin, write_approval, mutation):
    root, config = skill_home
    config["skills"]["write_approval"] = write_approval
    if mutation != "create":
        config["skills"]["write_approval"] = False
        _seed()
        config["skills"]["write_approval"] = write_approval
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    args = {
        "create": dict(action="create", name="bot-skill", content=VALID_SKILL_CONTENT),
        "patch": dict(action="patch", name="test-skill", old_string="Step 1", new_string="Bot step"),
        "delete": dict(action="delete", name="test-skill"),
        "operations": dict(action="", name="", operations=[
            {"action": "create", "name": "bot-skill", "content": VALID_SKILL_CONTENT},
        ]),
    }[mutation]
    with _origin(origin), bound_turn_author(BOT):
        result = _call(**args)

    assert result["success"] is False and not result.get("staged"), result
    assert "bot" in result["error"].lower() and "nothing was written or staged" in result["error"].lower()
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    pending = skill_home[0].parent / "pending" / "skills"
    assert not pending.exists() or list(pending.iterdir()) == []


def test_human_skill_mutation_and_owner_approved_replay_remain_valid(skill_home):
    root, config = skill_home
    with bound_turn_author(HUMAN):
        created = _call(action="create", name="test-skill", content=VALID_SKILL_CONTENT)
        patched = _call(action="patch", name="test-skill", old_string="Step 1", new_string="Owner step")
    assert created["success"] is True and patched["success"] is True
    assert "Owner step" in (root / "test-skill" / "SKILL.md").read_text(encoding="utf-8")

    config["skills"]["write_approval"] = True
    with bound_turn_author(HUMAN):
        staged = _call(action="create", name="approved-skill", content=VALID_SKILL_CONTENT)
    assert staged["success"] is True and staged["staged"] is True
    from approval import write_approval
    record = write_approval.get_pending(write_approval.SKILLS, staged["pending_id"])
    assert record is not None
    # A replay primitive cannot turn an ambient bot into the owner merely by entering its gate bypass.
    with bound_turn_author(BOT):
        refused = json.loads(apply_skill_pending(record["payload"], origin=record["origin"]))
    assert refused["success"] is False and "bot" in refused["error"].lower()
    assert not (root / "approved-skill").exists()

    with bound_turn_author(HUMAN):
        applied = json.loads(apply_skill_pending(record["payload"], origin=record["origin"]))
    assert applied["success"] is True and not applied.get("staged")
    assert (root / "approved-skill" / "SKILL.md").is_file()


def test_registry_dispatch_refuses_known_bot_skill_mutation(skill_home):
    root, _config = skill_home
    with bound_turn_author(BOT):
        result = json.loads(registry.dispatch("skill_manage", {"operations": [{
            "action": "create", "name": "registry-bot-skill", "content": VALID_SKILL_CONTENT,
        }]}))

    assert result["success"] is False and "bot" in result["error"].lower()
    assert not (root / "registry-bot-skill").exists()
