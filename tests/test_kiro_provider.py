"""``kiro:`` provider tests. No real Kiro CLI, account, network or model."""

import asyncio
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from freefall import accounts
from freefall.cli import _key_vendor, kiro_plan_check
from freefall.config import Config
from freefall.providers import get_provider, kiro
from freefall.providers.base import Message, ProviderError
from freefall.types import Frame

MSGS = [Message("system", "SYSTEM PROMPT"), Message("user", "Task: open a new Safari tab")]
FRAME = Frame(b"\xff\xd8jpeg", 64, 40, 0.0)
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="trusted CLI ownership checks need POSIX")


def make_exe(path: Path, mode: int = 0o755) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(mode)
    return path


@posix_only
def test_find_kiro_uses_trusted_paths_and_never_installs(tmp_path, monkeypatch):
    home = tmp_path / "home"
    exe = make_exe(home / ".local/bin/kiro-cli")
    monkeypatch.setattr(kiro.chatgpt, "_candidate_dirs", lambda value: [str(value / ".local/bin")])
    assert kiro.find_kiro(None, env={"PATH": "/usr/bin"}, home=home) == str(exe)
    assert kiro.find_kiro(None, env={"PATH": "."}, home=tmp_path / "nobody") is None
    assert kiro.find_kiro(SimpleNamespace(kiro_bin="kiro-cli"), env={}, home=home) is None
    assert kiro.find_kiro(SimpleNamespace(kiro_bin=str(exe)), env={}, home=home) == str(exe)


@posix_only
def test_untrusted_or_replaceable_kiro_cli_is_refused(tmp_path):
    exe = make_exe(tmp_path / "shared/kiro-cli", 0o757)
    try:
        assert kiro.find_kiro(SimpleNamespace(kiro_bin=str(exe)), env={}, home=tmp_path) is None
    finally:
        exe.chmod(0o755)


def test_repo_config_cannot_choose_kiro_binary(tmp_path, monkeypatch, capsys):
    import freefall.config as config

    repo = tmp_path / "repo"
    planted = make_exe(repo / "tools/kiro-cli")
    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "none.toml", config.CWD_CONFIG])
    monkeypatch.chdir(repo)
    (repo / "freefall.toml").write_text(f"kiro_bin = {json.dumps(str(planted))}\n", encoding="utf-8")
    cfg = config.load_config()
    assert cfg.kiro_bin == ""
    assert "kiro_bin" in capsys.readouterr().err
    assert config.load_config(repo / "freefall.toml").kiro_bin == str(planted)


def test_launch_is_kas_with_cli_auth_and_untrusted_workspace():
    assert kiro.launch_argv("/x/kiro-cli") == [
        "/x/kiro-cli",
        "acp",
        "--agent-engine",
        "v3",
        "--auth-method",
        "cli",
        "--workspace-trust",
        "untrusted",
    ]


def test_child_environment_strips_model_keys(tmp_path, monkeypatch):
    exe = make_exe(tmp_path / "bin/kiro-cli")
    env = {
        "HOME": str(tmp_path),
        "PATH": str(exe.parent),
        "OPENAI_API_KEY": "secret",
        "OPENROUTER_API_KEY": "secret",
        "FREEFALL_APP_KEYS": "OPENAI_API_KEY",
    }
    monkeypatch.setattr(kiro.chatgpt, "_candidate_dirs", lambda home: [])
    child = kiro.child_env(str(exe), env, tmp_path)
    assert child["KIRO_CLI_CLIENT_APPLICATION"] == "freefall"
    assert not {"OPENAI_API_KEY", "OPENROUTER_API_KEY", "FREEFALL_APP_KEYS"} & set(child)
    assert all(os.path.isabs(folder) for folder in child["PATH"].split(os.pathsep))


def test_registry_needs_no_key_and_allows_default_model():
    assert _key_vendor("kiro:") is None
    provider = get_provider("kiro:", Config(kiro_bin="/missing/kiro-cli"))
    assert provider.name == "kiro:claude-haiku-4.5" and provider.coordinate_space == "pixels"
    assert get_provider("kiro:auto", Config()).name == "kiro:auto"
    assert get_provider("kiro:gpt-5.6-luna", Config()).name == "kiro:gpt-5.6-luna"


def test_prompt_keeps_images_in_memory_and_names_the_planner_rules():
    blocks = kiro.build_prompt(MSGS, [FRAME])
    assert blocks[0]["type"] == "text" and "SYSTEM PROMPT" in blocks[0]["text"]
    assert "You have no tools" in kiro.AGENT_SPEC["prompt"] and kiro.AGENT_SPEC["tools"] == []
    assert blocks[1] == {"type": "image", "data": "/9hqcGVn", "mimeType": "image/jpeg"}


def test_doctor_checks_only_the_cli_sign_in_category():
    cfg = Config(provider="kiro:gpt-5.6-luna")
    line, fix = kiro_plan_check(
        cfg,
        find=lambda value: "/trusted/kiro-cli",
        status=lambda executable: accounts.SIGNED_IN,
    )
    assert line == "Kiro CLI at /trusted/kiro-cli, signed in; selected" and fix is None
    line, fix = kiro_plan_check(cfg, find=lambda value: None, status=lambda executable: accounts.SIGNED_IN)
    assert "not found" in line and fix == kiro.INSTALL_HINT


class MemoryTransport(kiro.Transport):
    def __init__(self):
        self.to_kiro: asyncio.Queue = asyncio.Queue()
        self.from_kiro: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []

    async def send(self, msg):
        self.sent.append(msg)
        await self.to_kiro.put(msg)

    async def recv(self):
        return await self.from_kiro.get()

    async def close(self):
        await self.from_kiro.put(None)


async def fake_kiro(t: MemoryTransport, on_prompt, *, images=True):
    while True:
        msg = await t.to_kiro.get()
        method, request_id = msg.get("method"), msg.get("id")
        if method == "initialize":
            capabilities = {"promptCapabilities": {"image": images}}
            await t.from_kiro.put({"jsonrpc": "2.0", "id": request_id, "result": {"agentCapabilities": capabilities}})
        elif method == "session/new":
            await t.from_kiro.put({"jsonrpc": "2.0", "id": request_id, "result": {"sessionId": "S"}})
        elif method in ("session/set_mode", "session/set_config_option"):
            await t.from_kiro.put({"jsonrpc": "2.0", "id": request_id, "result": {}})
        elif method == "session/prompt":
            await on_prompt(t, msg)
            await t.from_kiro.put({"jsonrpc": "2.0", "id": request_id, "result": {"stopReason": "end_turn"}})
        elif method == kiro.SESSION_DELETE:
            await t.from_kiro.put({"jsonrpc": "2.0", "id": request_id, "result": {"success": True}})
        elif method == "session/cancel":
            pass
        elif "id" in msg and "method" not in msg:
            pass


def update(kind: str, **fields):
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"sessionId": "S", "update": {"sessionUpdate": kind, **fields}},
    }


def run_memory(on_prompt, consume, *, images=True):
    async def go(workdir):
        transport = MemoryTransport()
        peer = asyncio.create_task(fake_kiro(transport, on_prompt, images=images))
        provider = kiro.KiroProvider(
            "gpt-5.6-luna",
            argv=["kiro-cli", "acp"],
            transport_factory=lambda argv: transport,
            workdir=workdir,
        )
        try:
            return await consume(provider), transport
        finally:
            peer.cancel()
            await kiro.close_all()

    with TemporaryDirectory() as workdir:
        return asyncio.run(go(workdir))


def test_streams_only_agent_text_and_deletes_each_kas_session():
    async def on_prompt(t, msg):
        blocks = msg["params"]["prompt"]
        assert blocks[0]["type"] == "text" and blocks[1]["type"] == "image"
        await t.from_kiro.put(update("agent_thought_chunk", content={"type": "thinking", "text": "hidden"}))
        await t.from_kiro.put(update("agent_message_chunk", content={"type": "text", "text": "press cmd+t\n"}))
        await t.from_kiro.put(update("agent_message_chunk", content={"type": "text", "text": 'done "opened"\n'}))

    async def consume(provider):
        return [chunk async for chunk in provider.stream(MSGS, images=[FRAME])]

    chunks, transport = run_memory(on_prompt, consume)
    assert chunks == ["press cmd+t\n", 'done "opened"\n']
    methods = [msg.get("method") for msg in transport.sent]
    assert methods[:5] == [
        "initialize",
        "session/new",
        "session/set_mode",
        "session/set_config_option",
        "session/prompt",
    ]
    assert methods[-1] == kiro.SESSION_DELETE
    init = transport.sent[0]["params"]
    assert init["protocolVersion"] == 1
    assert init["clientCapabilities"]["fs"] == {"readTextFile": False, "writeTextFile": False}
    created = transport.sent[1]["params"]
    assert Path(created["cwd"]).is_absolute() and created["mcpServers"] == []
    agent = created["_meta"]["kiro"]["customAgents"][0]
    assert agent["id"] == kiro.AGENT_ID and agent["tools"] == [] and agent["includeMcpJson"] is False
    mode = next(msg for msg in transport.sent if msg.get("method") == "session/set_mode")
    assert mode["params"] == {"sessionId": "S", "modeId": kiro.AGENT_ID}


def test_prewarmed_session_is_reused_across_task_turns():
    async def on_prompt(t, msg):
        await t.from_kiro.put(update("agent_message_chunk", content={"type": "text", "text": 'done "ok"\n'}))

    async def go(workdir):
        transport = MemoryTransport()
        peer = asyncio.create_task(fake_kiro(transport, on_prompt))
        factory = lambda argv: transport  # noqa: E731
        warm = kiro.KiroProvider("gpt-5.6-luna", argv=["kiro-cli", "acp"], transport_factory=factory, workdir=workdir)
        task = kiro.KiroProvider("gpt-5.6-luna", argv=["kiro-cli", "acp"], transport_factory=factory, workdir=workdir)
        try:
            await warm.warm()
            await task.begin_task()
            first = "".join([chunk async for chunk in task.stream(MSGS, images=[FRAME])])
            second = "".join([chunk async for chunk in task.stream(MSGS, images=[FRAME])])
            await task.end_task(replenish=False)
            return first, second, transport
        finally:
            peer.cancel()
            await kiro.close_all()

    with TemporaryDirectory() as workdir:
        first, second, transport = asyncio.run(go(workdir))
    assert first == second == 'done "ok"\n'
    methods = [msg.get("method") for msg in transport.sent]
    assert methods.count("session/new") == 1
    assert methods.count("session/prompt") == 2
    assert methods.count(kiro.SESSION_DELETE) == 1


def test_tool_call_fails_closed_cancels_and_deletes():
    async def on_prompt(t, msg):
        await t.from_kiro.put(update("tool_call", toolCallId="T", title="Run shell"))

    async def consume(provider):
        with pytest.raises(ProviderError, match="tried to use a tool"):
            async for _ in provider.stream(MSGS, images=[FRAME]):
                pass

    _, transport = run_memory(on_prompt, consume)
    methods = [msg.get("method") for msg in transport.sent]
    assert "session/cancel" in methods and methods[-1] == kiro.SESSION_DELETE


def test_permission_requests_are_cancelled_without_reaching_a_user():
    async def on_prompt(t, msg):
        await t.from_kiro.put(
            {
                "jsonrpc": "2.0",
                "id": "ask-1",
                "method": "session/request_permission",
                "params": {"sessionId": "S", "options": []},
            }
        )
        await t.from_kiro.put(update("agent_message_chunk", content={"type": "text", "text": 'done "ok"\n'}))

    async def consume(provider):
        return "".join([chunk async for chunk in provider.stream(MSGS, images=[FRAME])])

    text, transport = run_memory(on_prompt, consume)
    assert text == 'done "ok"\n'
    answer = next(msg for msg in transport.sent if msg.get("id") == "ask-1")
    assert answer["result"] == {"outcome": {"outcome": "cancelled"}}


def test_missing_image_capability_stops_before_a_session_exists():
    async def never(t, msg):
        pytest.fail("no prompt should be sent")

    async def consume(provider):
        with pytest.raises(ProviderError, match="did not advertise ACP image input"):
            async for _ in provider.stream(MSGS, images=[FRAME]):
                pass

    _, transport = run_memory(never, consume, images=False)
    assert [msg.get("method") for msg in transport.sent] == ["initialize"]
