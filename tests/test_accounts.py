"""Agent CLIs signed in on this computer, with fake CLIs in a throwaway home.

No real codex, claude or agy runs: PATH is empty and the fakes sit in the home's
~/.local/bin, which is searched first. Each fake is a tiny shell script."""

from __future__ import annotations

import stat
import sys
import time
from pathlib import Path

import pytest

from freefall import accounts
from freefall.cli import agent_accounts_check

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="shell-script fakes and POSIX ownership checks")


@pytest.fixture
def home(tmp_path: Path) -> Path:
    (tmp_path / ".local/bin").mkdir(parents=True)
    return tmp_path


def fake(home: Path, name: str, script: str) -> None:
    p = home / ".local/bin" / name
    p.write_text("#!/bin/sh\n" + script + "\n")
    p.chmod(0o755)


def by_id(cli_id: str) -> accounts.AgentCLI:
    return next(c for c in accounts.CLIS if c.id == cli_id)


def only(*ids: str) -> tuple[accounts.AgentCLI, ...]:
    return tuple(by_id(i) for i in ids)


def detect(home: Path, clis=accounts.CLIS, timeout: float = 3, **env: str) -> dict[str, str]:
    return accounts.detect(clis, env={"HOME": str(home), "PATH": "", **env}, home=home, timeout=timeout)


def test_signed_in_signed_out_and_missing(home):
    fake(home, "codex", '[ "$1 $2" = "login status" ] && echo "Logged in using ChatGPT" && exit 0; exit 9')
    fake(home, "claude", '[ "$1 $2" = "auth status" ] || exit 9; echo \'{"loggedIn": false}\'')
    # Only fakes under this home may be found: skip agy (a real one may be installed).
    found = detect(home, only("codex", "claude"))
    assert found == {"codex": accounts.SIGNED_IN, "claude": accounts.SIGNED_OUT}


def test_missing_cli(home, monkeypatch):
    # Nothing under this home, and the usual system folders hidden: not found.
    monkeypatch.setattr(accounts.chatgpt, "_candidate_dirs", lambda h: [str(h / ".local/bin")])
    assert detect(home) == {c.id: accounts.MISSING for c in accounts.CLIS}


def test_every_status_command(home, monkeypatch):
    monkeypatch.setattr(accounts.chatgpt, "_candidate_dirs", lambda h: [str(h / ".local/bin")])
    fake(home, "kiro-cli", '[ "$1 $2 $3" = "whoami --format json" ] && exit 0; exit 1')
    fake(home, "codex", 'echo "Logged in using an API key - sk-***"')
    fake(
        home,
        "claude",
        '[ "$1 $2" = "auth status" ] || exit 9; echo \'note\'; echo \'{"loggedIn": true, "subscriptionType": "max"}\'',
    )
    fake(home, "agy", '[ "$1 $2" = "login --status" ] && exit 0; exit 1')
    found = detect(home)
    assert found == {
        "kiro": accounts.SIGNED_IN,
        "codex": accounts.API_KEY_ONLY,
        "claude": accounts.SIGNED_IN,
        "antigravity": accounts.SIGNED_IN,
    }
    lines = accounts.summary(found)
    assert not any("max" in line or "sk-" in line for line in lines)  # only categories
    assert "Anthropic API key" in lines[2]


def test_a_hanging_cli_times_out_without_holding_up_the_others(home, monkeypatch):
    monkeypatch.setattr(accounts.chatgpt, "_candidate_dirs", lambda h: [str(h / ".local/bin")])
    fake(home, "kiro-cli", "exit 0")
    fake(home, "codex", "exec sleep 30")
    fake(home, "claude", "sleep 30 &\nwait")  # leaves a child holding the pipe
    fake(home, "agy", "exit 0")
    # Each probe has its own timeout. 4 s leaves the fast CLI room to start
    # on a loaded machine (at 1 s, `exit 0` itself timed out under load),
    # while the two hanging ones run past it either way.
    timeout = 4
    start = time.monotonic()
    found = detect(home, timeout=timeout)
    took = time.monotonic() - start
    assert found == {
        "kiro": accounts.SIGNED_IN,
        "codex": accounts.TIMED_OUT,
        "claude": accounts.TIMED_OUT,
        "antigravity": accounts.SIGNED_IN,
    }
    # In turn, the two hanging probes alone would take 2 x timeout.
    assert took < 2 * timeout - 1, f"probes ran in turn or waited past the deadline: {took:.1f}s"


def test_the_child_gets_no_keys(home):
    fake(home, "claude", '[ -z "$ANTHROPIC_API_KEY$OPENAI_API_KEY" ] || exit 3; echo \'{"loggedIn": true}\'')
    found = detect(home, only("claude"), ANTHROPIC_API_KEY="sk-test", OPENAI_API_KEY="sk-test")
    assert found == {"claude": accounts.SIGNED_IN}


def test_an_untrusted_cli_is_never_run(home, monkeypatch):
    monkeypatch.setattr(accounts.chatgpt, "_candidate_dirs", lambda h: [str(h / ".local/bin")])
    marker = home / "ran"
    fake(home, "agy", f"touch {marker}; exit 0")
    folder = home / ".local/bin"
    folder.chmod(folder.stat().st_mode | stat.S_IWOTH)  # world-writable: anyone could swap it
    try:
        assert detect(home, only("antigravity")) == {"antigravity": accounts.MISSING}
    finally:
        folder.chmod(0o755)
    assert not marker.exists()
    # A relative or current-folder PATH entry is never searched.
    monkeypatch.chdir(folder)
    assert accounts.find(by_id("antigravity"), env={"PATH": ".:bin"}, home=home / "nobody") is None


def test_classify_keeps_a_category_only():
    claude = by_id("claude").classify
    assert claude(0, '{"loggedIn": true}') == accounts.SIGNED_IN
    assert claude(0, "not json") == accounts.UNKNOWN
    assert claude(0, '{"loggedIn": "yes"}') == accounts.UNKNOWN
    assert claude(1, '{"loggedIn": true}') == accounts.SIGNED_OUT
    assert by_id("kiro").classify(0, '{"alias":"hidden"}') == accounts.SIGNED_IN
    assert by_id("kiro").classify(2, "") == accounts.SIGNED_OUT
    assert by_id("codex").classify(1, "Not logged in") == accounts.SIGNED_OUT
    assert by_id("antigravity").classify(2, "") == accounts.SIGNED_OUT


def test_doctor_lines_come_from_detect_only():
    lines = agent_accounts_check(
        lambda: {"kiro": accounts.SIGNED_IN, "codex": accounts.SIGNED_IN, "claude": accounts.MISSING}
    )
    assert lines[0] == "Kiro (kiro-cli): signed in; use provider kiro: (no API key)"
    assert lines[1] == "ChatGPT (codex): signed in; use provider chatgpt: (no API key)"
    assert lines[2] == "Claude (claude): not found"
    assert lines[3] == "Antigravity (agy): not found"
