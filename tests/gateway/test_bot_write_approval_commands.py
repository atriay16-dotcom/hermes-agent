"""Public pending-write controls keep the admitted command author as their authority."""

from contextlib import contextmanager

import pytest

from agent.turn_author import bound_turn_author
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_ingress import admission_author
from gateway.slash_commands import GatewaySlashCommandsMixin
from tests.tools.test_skill_manager_tool import VALID_SKILL_CONTENT, _skill_dir


BOT = {"id": "bot:approver", "name": "Approver Bot", "is_bot": True}
HUMAN = {"id": "owner", "name": "Owner", "is_bot": False}


@contextmanager
def _admitted(author):
    token = admission_author.set(author)
    try:
        yield
    finally:
        admission_author.reset(token)


def _event(command, *, bot=False):
    source = SessionSource(
        platform=Platform.TELEGRAM, chat_id="chat", user_id="transport-user",
        user_name="Transport User", is_bot=bot,
    )
    return MessageEvent(text=command, source=source)


def _runner():
    runner = GatewaySlashCommandsMixin()
    runner._session_key_for_source = lambda _source: "agent:main:telegram:dm:chat"
    runner._evict_cached_agent = lambda _key: None
    return runner


@pytest.fixture
def approval_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = {"memory": {"write_approval": True},
              "skills": {"write_approval": True, "guard_agent_created": False}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: config)
    root = tmp_path / "skills"
    root.mkdir()
    with _skill_dir(root):
        yield root, config


@pytest.mark.asyncio
async def test_public_gateway_bot_cannot_approve_skill_but_human_can(approval_home):
    from approval import write_approval as wa

    root, _config = approval_home
    record = wa.stage_write(wa.SKILLS, {
        "action": "create", "name": "approved-skill", "content": VALID_SKILL_CONTENT,
    }, summary="create approved-skill", origin="foreground")
    runner = _runner()

    with _admitted(dict(BOT)):
        refused = await runner._handle_skills_command(_event(f"/skills approve {record['id']}"))
    assert "bot" in refused.lower()
    assert wa.get_pending(wa.SKILLS, record["id"]) is not None
    assert not (root / "approved-skill").exists()

    with _admitted(dict(HUMAN)):
        approved = await runner._handle_skills_command(_event(f"/skills approve {record['id']}"))
    assert "Approved 1" in approved
    assert wa.get_pending(wa.SKILLS, record["id"]) is None
    assert (root / "approved-skill" / "SKILL.md").is_file()


@pytest.mark.asyncio
async def test_public_gateway_bot_cannot_approve_memory_or_disable_gate(approval_home):
    from approval import write_approval as wa

    _root, config = approval_home
    record = wa.stage_write(wa.MEMORY, {
        "action": "add", "target": "memory", "content": "owner-reviewed fact",
    }, summary="add owner-reviewed fact", origin="foreground")
    runner = _runner()

    with _admitted(dict(BOT)):
        refused = await runner._handle_memory_command(_event(f"/memory approve {record['id']}"))
        mode = await runner._handle_skills_command(_event("/skills approval off"))
    assert "bot" in refused.lower() and "bot" in mode.lower()
    assert wa.get_pending(wa.MEMORY, record["id"]) is not None
    assert not (approval_home[0].parent / "memories" / "MEMORY.md").exists()
    assert config["skills"]["write_approval"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("subsystem", ["memory", "skills"])
@pytest.mark.parametrize(
    "alias,value,initial,enabled",
    [
        pytest.param("approval", "on", False, True, id="approval-on"),
        pytest.param("approval", "off", True, False, id="approval-off"),
        pytest.param("mode", "enable", False, True, id="mode-enable"),
        pytest.param("mode", "disable", True, False, id="mode-disable"),
    ],
)
async def test_public_gateway_bot_cannot_change_approval_policy(
        approval_home, monkeypatch, subsystem, alias, value, initial, enabled):
    _root, config = approval_home
    config[subsystem]["write_approval"] = initial
    reads, writes, evictions = [], [], []

    def _read_config(path):
        reads.append(path)
        return config

    def _persist(path, user_config):
        writes.append((path, user_config))

    monkeypatch.setattr("hermes_cli.config.read_user_config_raw", _read_config)
    monkeypatch.setattr("gateway.slash_commands.atomic_config_write", _persist)
    runner = _runner()
    monkeypatch.setattr(runner, "_evict_cached_agent", evictions.append)
    handler = getattr(runner, f"_handle_{subsystem}_command")
    event = _event(f"/{subsystem} {alias} {value}")

    with _admitted(dict(BOT)):
        refused = await handler(event)

    assert "bot" in refused.lower()
    assert config[subsystem]["write_approval"] is initial
    assert reads == []
    assert writes == []
    assert evictions == []

    with _admitted(dict(HUMAN)):
        changed = await handler(event)

    expected = "on" if enabled else "off"
    assert changed == f"{subsystem}.write_approval set to '{expected}'."
    assert config[subsystem]["write_approval"] is enabled
    assert len(reads) == 1
    assert len(writes) == 1
    assert writes[0][1][subsystem]["write_approval"] is enabled
    assert evictions == ["agent:main:telegram:dm:chat"]


def test_shared_handler_and_replay_primitives_refuse_bot_before_state_access(approval_home):
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from approval import write_approval as wa
    from tools.memory_tool import MemoryStore, apply_memory_pending

    class UnreadableStore(MemoryStore):
        def target_enabled(self, target):
            raise AssertionError("bot refusal must precede store access")

    writes = []
    with bound_turn_author(BOT):
        approval = handle_pending_subcommand(wa.MEMORY, ["approve", "missing"], memory_store=UnreadableStore())
        mode = handle_pending_subcommand(wa.SKILLS, ["approval", "off"], set_mode_fn=writes.append)
        replay = apply_memory_pending(
            {"action": "add", "target": "memory", "content": "bot fact"}, UnreadableStore())

    assert "bot" in approval.lower() and "bot" in mode.lower()
    assert replay["success"] is False and "bot" in replay["error"].lower()
    assert writes == []
