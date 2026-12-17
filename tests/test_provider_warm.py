"""Warm only the selected path: a session with the Codex planner starts its
app-server when it opens, so the first request does not wait for it. One
app-server, never two; nothing about the screen is sent; closing the session
mid-start leaves no process; other planners start nothing. Stub Codex only."""

import asyncio
import json
import stat
import sys
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from websockets.asyncio.client import unix_connect
from websockets.asyncio.server import unix_serve

import pytest
from test_chatgpt_provider import STUB, _ignore_real_codex_install, jpeg_frame, send  # noqa: F401  (autouse fixture)

from freefall.config import Config
from freefall.providers import chatgpt
from freefall.server import Hub
from freefall.server import session as session_mod

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="no Codex is trusted on Windows yet")


@pytest.fixture
def codex(tmp_path):
    """The stub as a `codex` executable, as in test_chatgpt_provider.py: its
    settings travel in a file, since Codex gets a trimmed environment."""
    exe = tmp_path / "bin" / "codex"
    exe.parent.mkdir()
    settings = tmp_path / "stub-settings.json"
    log = tmp_path / "codex.jsonl"
    settings.write_text(json.dumps({"CODEX_STUB_LOG": str(log), "CODEX_STUB_MODE": "lines"}), encoding="utf-8")
    exe.write_text(
        f"#!{sys.executable}\nimport json, os, runpy\n"
        f"os.environ.update(json.load(open({str(settings)!r}, encoding='utf-8')))\n"
        f"runpy.run_path({str(STUB)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

    def entries():
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    return SimpleNamespace(exe=str(exe), entries=entries, home=tmp_path)


def stub_settings(codex, **env):
    path = codex.home / "stub-settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings.update({k: str(v) for k, v in env.items()})
    path.write_text(json.dumps(settings), encoding="utf-8")


def app_servers(codex):
    return [e for e in codex.entries() if e.get("argv", [None])[0] == "app-server"]


async def session(hub, work):
    with TemporaryDirectory(dir="/tmp") as tmp:
        async with (
            unix_serve(hub.websocket, tmp + "/ws"),
            unix_connect(tmp + "/ws", uri="ws://localhost/v1/session") as ws,
        ):
            await send(ws, "session.create", mode="dry-run", modes=["dry-run"], target_app="FixtureApp")
            async with asyncio.timeout(5):
                while json.loads(await ws.recv())["type"] != "session.created":
                    pass
            return await work(ws, next(iter(hub.sessions)))


async def run_task(ws, text="open a new Safari tab"):
    """Send a task, acknowledge its commands; seconds from sending it to
    its first command, and the final task state."""
    await ws.send(jpeg_frame())
    t0 = time.monotonic()
    first = None
    await send(ws, "input.text.append", text=text)
    async with asyncio.timeout(20):
        while True:
            ev = json.loads(await ws.recv())
            d = ev["data"]
            if ev["type"] == "computer.commands":
                first = first or time.monotonic() - t0
                for c in d["cmds"]:
                    await send(ws, "computer.command.results", results=[dict(cmd_id=c["cmd_id"], at=1, ok=True)])
            elif ev["type"] == "task.updated" and d.get("state") in ("done", "stopped", "failed"):
                return first, d["state"]


def config(codex):
    return Config(provider="chatgpt:", decider="local", codex_bin=codex.exe, data_dir=str(codex.home / "data"))


START_S = 2.0  # the stub app-server's injected start


def test_the_app_server_starts_when_the_session_opens_and_serves_the_first_task(codex):
    stub_settings(codex, CODEX_STUB_START_MS=int(START_S * 1000))

    async def work(ws, s):
        # While the user is still talking: wait for the warm-up itself, not a
        # wall-clock window (a cold interpreter can take over a second just
        # to launch the stub).
        assert s.warming is not None
        await asyncio.wait_for(asyncio.shield(s.warming), 30)
        assert len(app_servers(codex)) == 1  # started before any request
        assert not [e for e in codex.entries() if "in" in e and e["in"].get("method") == "thread/start"]
        return await run_task(ws)

    async def go():
        try:
            return await session(Hub(config(codex)), work)
        finally:
            await chatgpt.close_all()

    first, state = asyncio.run(go())
    assert state == "done"
    assert len(app_servers(codex)) == 1  # the task reused it
    # A request that waited for a start would take at least START_S.
    assert first < START_S, f"first command {first * 1000:.0f} ms: the {START_S:.0f} s start was not hidden"


def test_a_request_during_the_start_waits_for_it_and_starts_no_second_one(codex):
    stub_settings(codex, CODEX_STUB_START_MS=600)

    async def work(ws, s):
        return await run_task(ws)  # at once, while the app-server is still starting

    async def go():
        try:
            return await session(Hub(config(codex)), work)
        finally:
            await chatgpt.close_all()

    _, state = asyncio.run(go())
    assert state == "done"
    assert len(app_servers(codex)) == 1


def test_closing_the_session_mid_start_leaves_no_app_server(codex):
    stub_settings(codex, CODEX_STUB_START_MS=3000)

    async def work(ws, s):
        await asyncio.sleep(0.3)
        assert s.warming is not None and not s.warming.done()
        return s

    async def go():
        hub = Hub(config(codex))
        s = await session(hub, work)
        # The server closes the session (and cancels the warm-up) after the socket.
        await asyncio.wait({s.warming}, timeout=10)
        assert s.warming.done()
        return dict(chatgpt._CLIENTS)

    assert asyncio.run(go()) == {}


def test_provider_task_lifecycle_wraps_every_planner_run(monkeypatch):
    events = []

    class LifecycleProvider:
        name = "kiro:test"
        supports_images = True
        supports_audio_in = False
        coordinate_space = "pixels"

        async def warm(self):
            events.append("warm")

        async def begin_task(self):
            events.append("begin")

        async def end_task(self):
            events.append("end")

        async def stream(self, messages, **kwargs):
            yield 'done "ok"\n'

    monkeypatch.setattr(session_mod, "get_provider", lambda *args, **kwargs: LifecycleProvider())

    async def work(ws, s):
        assert s.warming is not None
        await s.warming
        return await run_task(ws, text="finish the test")

    first, state = asyncio.run(session(Hub(Config(provider="kiro:test", decider="fake")), work))
    assert first is not None and state == "done"
    assert events == ["warm", "begin", "end"]


def test_other_planners_start_nothing(monkeypatch):
    built = []
    monkeypatch.setattr(session_mod, "get_provider", lambda *a, **k: built.append(a) or None)

    async def work(ws, s):
        await asyncio.sleep(0.1)
        return s.warming

    for provider in ("fake:demo", "openai:gpt-6-luna", "openrouter:google/gemini-3.1-flash-lite"):
        assert asyncio.run(session(Hub(Config(provider=provider, decider="fake")), work)) is None
    assert built == []
