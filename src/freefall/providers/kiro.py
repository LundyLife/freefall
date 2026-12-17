"""Kiro provider: plan through the user's signed-in Kiro CLI and KAS.

``kiro:<model>`` starts ``kiro-cli acp`` over stdio. The CLI owns its login;
Freefall never reads or receives a credential. Each planner turn gets a fresh
KAS session in an empty private folder, sends screenshots as in-memory ACP image
blocks, accepts only streamed assistant text, and deletes the KAS session when
the turn ends. Tool calls and permission requests fail closed: KAS plans and
Freefall alone acts through its existing parser and safety gate.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import json
import os
import signal
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence

from .. import __version__
from . import chatgpt
from .base import Delta, Frame, Message, ProviderError, StreamTiming, ToolSpec

PROTOCOL_VERSION = 1  # KAS speaks the standard ACP v1 dialect.
SESSION_DELETE = "_kiro/session/delete"
AGENT_ID = "freefall-planner"
DEFAULT_MODEL = "claude-haiku-4.5"
TOOL_UPDATES = {"tool_call", "tool_call_update"}
INSTALL_HINT = (
    "Freefall could not find a trusted Kiro CLI. Install Kiro CLI yourself, run `kiro-cli login`, "
    "or set kiro_bin / FREEFALL_KIRO_BIN to its absolute path."
)
SIGN_IN_HINT = "Run `kiro-cli login` in Terminal."

AGENT_PROMPT = """You are Freefall's planner for voice-and-screen computer control.
You have no tools. Never request shell, file, web, browser, MCP, or subagent work.
The user's prompt contains the full Freefall command grammar and current screen context.
Reply with plain Freefall command lines only, one command per line. Do not use Markdown.
Freefall validates every line through its parser and safety gate before acting.
"""

AGENT_SPEC: dict[str, Any] = {
    "id": AGENT_ID,
    "description": "A tool-free planner that writes only Freefall command lines.",
    "prompt": AGENT_PROMPT,
    "tools": [],
    "includeMcpJson": False,
}

_ENV_KEEP = chatgpt._ENV_KEEP | {"KIRO_CLI_CLIENT_APPLICATION"}


def find_kiro(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to a trusted ``kiro-cli``, or None. Never installs it."""
    if chatgpt.ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (getattr(config, "kiro_bin", "") or env.get("FREEFALL_KIRO_BIN") or "").strip()
    if explicit:
        path = os.path.expanduser(explicit)
        return chatgpt.trusted_executable(path) if os.path.isabs(path) else None
    seen: set[str] = set()
    for folder in [*chatgpt._candidate_dirs(home or Path.home()), *chatgpt._path_dirs(env)]:
        if folder in seen or not chatgpt._safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = chatgpt.trusted_executable(os.path.join(folder, "kiro-cli"))
        if found:
            return found
    return None


def child_env(kiro: str, env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    """Small Kiro CLI environment: login home and network settings, never API keys."""
    source = os.environ if env is None else env
    out = {k: v for k, v in source.items() if k in _ENV_KEEP or k.startswith("LC_")}
    folders = [
        os.path.dirname(kiro),
        os.path.dirname(os.path.realpath(kiro)),
        *chatgpt._candidate_dirs(home or Path.home()),
        "/usr/bin",
        "/bin",
        "/usr/sbin",
        "/sbin",
    ]
    path: list[str] = []
    for folder in folders:
        if folder not in path and os.path.isdir(folder) and chatgpt._safe_owner(Path(folder)):
            path.append(folder)
    out["PATH"] = os.pathsep.join(path)
    out["KIRO_CLI_CLIENT_APPLICATION"] = "freefall"
    return out


def launch_argv(kiro: str) -> list[str]:
    """The supported KAS ACP launch: Kiro owns auth, the workspace is untrusted."""
    return [
        kiro,
        "acp",
        "--agent-engine",
        "v3",
        "--auth-method",
        "cli",
        "--workspace-trust",
        "untrusted",
    ]


class Transport:
    async def send(self, msg: dict) -> None:
        raise NotImplementedError

    async def recv(self) -> dict | None:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError

    def stderr_tail(self) -> str:
        return ""


_LIVE_PIDS: set[int] = set()


@atexit.register
def _kill_leftovers() -> None:
    for pid in list(_LIVE_PIDS):
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass


class ProcessTransport(Transport):
    """Run Kiro CLI in its own process group and speak JSON-RPC on stdio."""

    def __init__(self, argv: list[str], env: dict[str, str] | None = None):
        self.argv = argv
        self.env = child_env(argv[0]) if env is None else env
        self.proc: asyncio.subprocess.Process | None = None
        self._err: deque[str] = deque(maxlen=20)
        self._err_task: asyncio.Task | None = None

    async def start(self) -> None:
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                cwd=str(Path.home()),
                env=self.env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=32 * 1024 * 1024,
                start_new_session=True,
            )
        except OSError as exc:
            raise ProviderError(f"could not start Kiro CLI ({exc.strerror or exc})") from exc
        _LIVE_PIDS.add(self.proc.pid)
        self._err_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self.proc and self.proc.stderr
        while line := await self.proc.stderr.readline():
            self._err.append(line.decode("utf-8", "replace").rstrip())

    def stderr_tail(self) -> str:
        return " | ".join(list(self._err)[-3:])[-400:]

    async def send(self, msg: dict) -> None:
        if not self.proc or not self.proc.stdin or self.proc.stdin.is_closing():
            raise ProviderError("Kiro CLI is not running")
        self.proc.stdin.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())
        try:
            await self.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise ProviderError("Kiro CLI closed its input") from exc

    async def recv(self) -> dict | None:
        assert self.proc and self.proc.stdout
        while True:
            try:
                line = await self.proc.stdout.readline()
            except (ValueError, asyncio.LimitOverrunError):
                continue
            if not line:
                return None
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                return msg

    async def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.returncode is None:
            try:
                if proc.stdin and not proc.stdin.is_closing():
                    proc.stdin.close()
                async with asyncio.timeout(2):
                    await proc.wait()
            except (TimeoutError, ProcessLookupError, OSError):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    await proc.wait()
                except (ProcessLookupError, OSError):
                    pass
        _LIVE_PIDS.discard(proc.pid)
        if self._err_task:
            self._err_task.cancel()


class KiroClient:
    """Minimal ACP client: images and assistant text in, every tool denied."""

    def __init__(self, transport: Transport):
        self.t = transport
        self._next = 0
        self._pending: dict[Any, asyncio.Future] = {}
        self._sessions: dict[str, asyncio.Queue] = {}
        self._reader: asyncio.Task | None = None
        self.closed = False
        self.supports_images = False
        self.loop = asyncio.get_running_loop()

    async def start(self) -> None:
        self._reader = asyncio.create_task(self._read_loop())
        result = await self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "clientInfo": {"name": "freefall", "version": __version__},
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False},
                    "terminal": False,
                },
            },
            timeout=30,
        )
        capabilities = result.get("agentCapabilities") if isinstance(result, dict) else None
        prompt = capabilities.get("promptCapabilities") if isinstance(capabilities, dict) else None
        self.supports_images = isinstance(prompt, dict) and prompt.get("image") is True
        if not self.supports_images:
            raise ProviderError("Kiro CLI did not advertise ACP image input, so Freefall refused to send the screen")

    async def _read_loop(self) -> None:
        try:
            while (msg := await self.t.recv()) is not None:
                if "method" in msg:
                    await self._handle_method(msg)
                elif "id" in msg:
                    future = self._pending.pop(msg["id"], None)
                    if future and not future.done():
                        future.set_result(msg)
        except ProviderError:
            pass
        finally:
            self.closed = True
            detail = self.t.stderr_tail()
            gone = ProviderError("Kiro CLI stopped" + (f": {detail}" if detail else ""))
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(gone)
            self._pending.clear()
            for queue in self._sessions.values():
                queue.put_nowait(None)

    async def _handle_method(self, msg: dict) -> None:
        method = msg.get("method")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        session_id = params.get("sessionId")
        if method == "session/update" and isinstance(session_id, str):
            queue = self._sessions.get(session_id)
            if queue is not None:
                queue.put_nowait(msg)
            return
        if "id" not in msg:
            return
        if method == "session/request_permission":
            await self.reply(msg["id"], {"outcome": {"outcome": "cancelled"}})
        else:
            await self.reply(msg["id"], error={"code": -32601, "message": "not supported by Freefall"})

    async def request(self, method: str, params: dict, timeout: float = 90) -> Any:
        if self.closed:
            raise ProviderError("Kiro CLI is not running")
        self._next += 1
        request_id = self._next
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        await self.t.send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        try:
            async with asyncio.timeout(timeout):
                msg = await future
        except TimeoutError as exc:
            self._pending.pop(request_id, None)
            raise ProviderError(f"Kiro CLI did not answer {method} in {timeout:.0f} s") from exc
        if "error" in msg:
            error = msg["error"] if isinstance(msg["error"], dict) else {}
            words = str(error.get("message") or "error")[:200]
            if "login" in words.lower() or "auth" in words.lower():
                words += f". {SIGN_IN_HINT}"
            raise ProviderError(f"Kiro {method} failed: {words}")
        return msg.get("result")

    async def notify(self, method: str, params: dict) -> None:
        if not self.closed:
            await self.t.send({"jsonrpc": "2.0", "method": method, "params": params})

    async def reply(self, request_id: Any, result: Any = None, error: dict | None = None) -> None:
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id}
        body.update({"error": error} if error is not None else {"result": result})
        try:
            await self.t.send(body)
        except ProviderError:
            pass

    def subscribe(self, session_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        self._sessions[session_id] = queue
        if self.closed:
            queue.put_nowait(None)
        return queue

    def unsubscribe(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def close(self) -> None:
        self.closed = True
        await self.t.close()
        if self._reader:
            self._reader.cancel()


_CLIENTS: dict[tuple[str, ...], KiroClient] = {}
_LOCKS: dict[tuple[str, ...], tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}


async def shared_client(
    argv: list[str], transport_factory: Callable[[list[str]], Transport] | None = None
) -> KiroClient:
    loop = asyncio.get_running_loop()
    key = tuple(argv)
    if key not in _LOCKS or _LOCKS[key][0] is not loop:
        _LOCKS[key] = (loop, asyncio.Lock())
    async with _LOCKS[key][1]:
        client = _CLIENTS.get(key)
        if client is not None and not client.closed and client.loop is loop:
            return client
        transport = transport_factory(argv) if transport_factory else ProcessTransport(argv)
        if hasattr(transport, "start"):
            await transport.start()
        client = KiroClient(transport)
        try:
            await client.start()
        except BaseException:
            await client.close()
            raise
        _CLIENTS[key] = client
        return client


@dataclass
class SessionHandle:
    client: KiroClient
    session_id: str
    queue: asyncio.Queue
    pool_key: tuple[tuple[str, ...], str, str]


_READY_SESSIONS: dict[tuple[tuple[str, ...], str, str], SessionHandle] = {}
_SESSIONS: dict[tuple[int, str], SessionHandle] = {}
_POOL_LOCKS: dict[tuple[tuple[str, ...], str, str], tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}
_WARM_TASKS: set[asyncio.Task] = set()
_CLOSING = False


def _pool_lock(key: tuple[tuple[str, ...], str, str]) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    if key not in _POOL_LOCKS or _POOL_LOCKS[key][0] is not loop:
        _POOL_LOCKS[key] = (loop, asyncio.Lock())
    return _POOL_LOCKS[key][1]


async def _delete_handle(handle: SessionHandle) -> None:
    _READY_SESSIONS.pop(handle.pool_key, None)
    _SESSIONS.pop((id(handle.client), handle.session_id), None)
    handle.client.unsubscribe(handle.session_id)
    if handle.client.closed:
        return
    try:
        await handle.client.request(SESSION_DELETE, {"sessionId": handle.session_id}, timeout=10)
    except Exception:
        await handle.client.close()
        raise


async def close_all() -> None:
    """Delete every disposable KAS session, then stop each Kiro CLI process."""
    global _CLOSING
    _CLOSING = True
    tasks = list(_WARM_TASKS)
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    _WARM_TASKS.clear()
    for handle in list(_SESSIONS.values()):
        try:
            await _delete_handle(handle)
        except Exception:
            pass
    _READY_SESSIONS.clear()
    _SESSIONS.clear()
    for key, client in list(_CLIENTS.items()):
        _CLIENTS.pop(key, None)
        await client.close()
    _LOCKS.clear()
    _POOL_LOCKS.clear()
    _CLOSING = False


def _message_text(messages: Sequence[Message]) -> str:
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    conversation = [m for m in messages if m.role != "system" and m.content]
    if len(conversation) == 1:
        user = conversation[0].content
    else:
        user = "\n\n".join(f"[{m.role}]\n{m.content}" for m in conversation)
    return system + "\n\n" + (user or "Look at the screen and choose the next commands.")


def build_prompt(messages: Sequence[Message], images: Sequence[Frame]) -> list[dict[str, str]]:
    """ACP prompt blocks. Screens stay in memory and are never written to disk."""
    blocks: list[dict[str, str]] = [{"type": "text", "text": _message_text(messages)}]
    blocks.extend(
        {
            "type": "image",
            "data": base64.b64encode(frame.jpeg).decode("ascii"),
            "mimeType": "image/jpeg",
        }
        for frame in images
    )
    return blocks


def _text_from_update(msg: dict) -> tuple[str, str]:
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    update = params.get("update") if isinstance(params.get("update"), dict) else {}
    kind = str(update.get("sessionUpdate") or "")
    content = update.get("content") if isinstance(update.get("content"), dict) else {}
    text = content.get("text") or update.get("text")
    thinking = content.get("type") in ("thinking", "reasoning") or kind == "agent_thought_chunk"
    return kind, "" if thinking or not isinstance(text, str) else text


class KiroProvider:
    """Plans with a selected Kiro model through KAS and the user's Kiro login."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        *,
        kiro_bin: str | None = None,
        workdir: str | None = None,
        argv: list[str] | None = None,
        transport_factory: Callable[[list[str]], Transport] | None = None,
        turn_timeout_s: float = 90.0,
    ):
        if model in ("", "default"):
            self.model = DEFAULT_MODEL
        else:
            self.model = "" if model == "auto" else model
        self.name = f"kiro:{self.model or 'auto'}"
        self.kiro_bin = kiro_bin
        self.workdir = workdir
        self._argv = argv
        self._factory = transport_factory
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()
        self._session: SessionHandle | None = None
        self._in_task = False

    def _launch(self) -> list[str]:
        if self._argv is None:
            if not self.kiro_bin:
                raise ProviderError(chatgpt.ownership_issue() or INSTALL_HINT)
            self._argv = launch_argv(self.kiro_bin)
        return self._argv

    async def _client(self) -> KiroClient:
        argv = await asyncio.to_thread(self._launch) if self._argv is None else self._argv
        client = await shared_client(argv, self._factory)
        return client

    async def _resources(self) -> tuple[KiroClient, Path, tuple[tuple[str, ...], str, str]]:
        argv = await asyncio.to_thread(self._launch) if self._argv is None else self._argv
        client = await shared_client(argv, self._factory)
        workdir = Path(self.workdir or Path.home() / ".freefall" / "kiro-workdir")
        workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            workdir.chmod(0o700)
        except OSError:
            pass
        return client, workdir, (tuple(argv), self.model, str(workdir))

    async def _new_session(self) -> SessionHandle:
        client, workdir, key = await self._resources()
        session_id = ""
        try:
            created = await client.request(
                "session/new",
                {
                    "cwd": str(workdir),
                    "mcpServers": [],
                    "_meta": {"kiro": {"customAgents": [dict(AGENT_SPEC)]}},
                },
                timeout=30,
            )
            session_id = str((created or {}).get("sessionId") or "")
            if not session_id:
                raise ProviderError("Kiro CLI did not create a KAS session")
            queue = client.subscribe(session_id)
            handle = SessionHandle(client, session_id, queue, key)
            _SESSIONS[(id(client), session_id)] = handle
            await client.request(
                "session/set_mode",
                {"sessionId": session_id, "modeId": AGENT_ID},
                timeout=15,
            )
            if self.model:
                await client.request(
                    "session/set_config_option",
                    {"sessionId": session_id, "configId": "model", "value": self.model},
                    timeout=15,
                )
            return handle
        except BaseException:
            if session_id:
                handle = _SESSIONS.get((id(client), session_id))
                if handle is not None:
                    try:
                        await _delete_handle(handle)
                    except Exception:
                        pass
            raise

    async def warm(self) -> None:
        """Start Kiro ACP and hold one empty KAS session for the next task."""
        _client, _workdir, key = await self._resources()
        async with _pool_lock(key):
            ready = _READY_SESSIONS.get(key)
            if ready is not None and not ready.client.closed:
                return
            if ready is not None:
                _READY_SESSIONS.pop(key, None)
            _READY_SESSIONS[key] = await self._new_session()

    async def begin_task(self) -> None:
        """Claim a prewarmed session. Later planner turns reuse this session."""
        if self._session is not None:
            self._in_task = True
            return
        _client, _workdir, key = await self._resources()
        async with _pool_lock(key):
            handle = _READY_SESSIONS.pop(key, None)
            if handle is None or handle.client.closed:
                handle = await self._new_session()
            self._session = handle
        self._in_task = True

    async def _replenish(self) -> None:
        try:
            await self.warm()
        except asyncio.CancelledError:
            raise
        except Exception:
            pass  # the next task reports a cold-start failure in plain words

    async def end_task(self, *, replenish: bool = True) -> None:
        """Delete the task's KAS session, then prewarm an empty replacement."""
        handle, self._session = self._session, None
        self._in_task = False
        if handle is not None:
            await _delete_handle(handle)
        if replenish and not _CLOSING:
            task = asyncio.create_task(self._replenish())
            _WARM_TASKS.add(task)
            task.add_done_callback(_WARM_TASKS.discard)

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        del tools, max_tokens  # KAS receives no tools; Freefall keeps the output cap in its prompt.
        self.timing = StreamTiming()
        standalone = self._session is None
        if standalone:
            await self.begin_task()
        handle = self._session
        if handle is None:  # defensive: begin_task either sets one or raises
            raise ProviderError("KAS session is unavailable")
        client, session_id, queue = handle.client, handle.session_id, handle.queue
        offset = 0
        prompt_task: asyncio.Task | None = None
        try:
            prompt_task = asyncio.create_task(
                client.request(
                    "session/prompt",
                    {"sessionId": session_id, "prompt": build_prompt(messages, images)},
                    timeout=self.turn_timeout_s,
                )
            )
            self.timing.mark_headers()
            while not prompt_task.done():
                try:
                    async with asyncio.timeout(0.1):
                        msg = await queue.get()
                except TimeoutError:
                    continue
                if msg is None:
                    raise ProviderError("Kiro CLI stopped during the planner turn")
                kind, text = _text_from_update(msg)
                if kind in TOOL_UPDATES:
                    await client.notify("session/cancel", {"sessionId": session_id})
                    raise ProviderError("KAS tried to use a tool; Freefall allows Kiro to plan only")
                if kind == "agent_message_chunk" and text:
                    self.timing.mark_token()
                    yield Delta(text, offset)
                    offset += len(text)
            await prompt_task
            self.timing.mark_done()
            if offset == 0:
                raise ProviderError("KAS returned no planner text")
        except asyncio.CancelledError:
            if session_id:
                await client.notify("session/cancel", {"sessionId": session_id})
            raise
        finally:
            if prompt_task and not prompt_task.done():
                prompt_task.cancel()
            if standalone:
                await self.end_task(replenish=False)


def create(model: str, config) -> KiroProvider:
    kiro = find_kiro(config)
    workdir = str(Path(config.data_dir).expanduser() / "kiro-workdir")
    return KiroProvider(
        model,
        kiro_bin=kiro,
        workdir=workdir,
    )
