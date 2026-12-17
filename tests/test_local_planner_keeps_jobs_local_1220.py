"""public #1220: a planner on this computer keeps every job on this computer.

With Ollama (or another loopback server) as the planner, an OpenAI key that
happens to be in the environment must not send frames to the default OpenAI
safety checker, nor push-to-talk audio to the default OpenAI speech-to-text.
Only a job the user named (config file, FREEFALL_* variable or flag) may
go to a hosted model.
"""

import asyncio
import os

import pytest
from test_ptt_overlay_fits import _listen

from freefall import config as config_mod
from freefall.audio.stt import OffSTT, SpeechOff, make_stt
from freefall.config import Config, load_config
from freefall.safety import egress
from freefall.server.session import OVERLAY_CHARS

HOSTED_DECIDER = Config().decider
HOSTED_STT = Config().stt


@pytest.fixture
def env(monkeypatch, tmp_path):
    """No user config, no FREEFALL_/FREEFALL_ variables; an OpenAI key set."""
    for name in list(os.environ):
        if name.startswith(("FREEFALL_", "FREEFALL_")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(config_mod, "CONFIG_PATHS", [tmp_path / "none.toml"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    return monkeypatch


def test_defaults_are_hosted():
    # The premise: without this fix, both jobs would go to OpenAI.
    assert HOSTED_DECIDER.startswith("openai:")
    assert HOSTED_STT.startswith("openai:")


@pytest.mark.parametrize("provider", ["ollama:qwen3-vl:8b", "lmstudio:m", "vllm:m", "openai-compatible:m"])
def test_a_local_planner_keeps_the_safety_check_and_voice_local(env, provider):
    if provider.startswith("openai-compatible"):
        env.setenv("FREEFALL_OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:9000/v1")
    cfg = load_config(overrides={"provider": provider})
    assert cfg.decider == "local"
    assert cfg.stt == "off"
    assert len(cfg.kept_local) == 2
    assert f"instead of {HOSTED_DECIDER}" in cfg.kept_local[0]
    assert HOSTED_STT in cfg.kept_local[1]


def test_kiro_planner_keeps_only_the_safety_check_local(env):
    cfg = load_config(overrides={"provider": "kiro:claude-haiku-5.5"})
    assert cfg.decider == "local"
    assert cfg.stt == HOSTED_STT  # voice keeps its separate user choice
    assert len(cfg.kept_local) == 1 and "uses KAS for planning" in cfg.kept_local[0]


def test_a_hosted_planner_changes_nothing(env):
    cfg = load_config(overrides={"provider": "openrouter:google/gemini-3.1-flash-lite"})
    assert (cfg.decider, cfg.stt, cfg.kept_local) == (HOSTED_DECIDER, HOSTED_STT, [])


def test_ollama_on_another_host_is_not_local(env):
    env.setenv("FREEFALL_ALLOW_CLEARTEXT_BASE_URL", "1")
    env.setenv("FREEFALL_OLLAMA_BASE_URL", "http://gpu-box.lan:11434/v1")
    cfg = load_config(overrides={"provider": "ollama:m"})
    assert (cfg.decider, cfg.stt, cfg.kept_local) == (HOSTED_DECIDER, HOSTED_STT, [])


def test_a_flag_names_the_job(env):
    cfg = load_config(overrides={"provider": "ollama:m", "decider": HOSTED_DECIDER, "stt": HOSTED_STT})
    assert (cfg.decider, cfg.stt, cfg.kept_local) == (HOSTED_DECIDER, HOSTED_STT, [])


def test_a_variable_names_the_job(env):
    env.setenv("FREEFALL_DECIDER", "anthropic:claude-haiku-5-5")
    cfg = load_config(overrides={"provider": "ollama:m"})
    assert cfg.decider == "anthropic:claude-haiku-5-5"
    assert cfg.stt == "off"


def test_the_user_config_names_the_job(env, tmp_path):
    user = tmp_path / "user.toml"
    user.write_text(f'stt = "{HOSTED_STT}"\n')
    env.setattr(config_mod, "CONFIG_PATHS", [user])
    cfg = load_config(overrides={"provider": "ollama:m"})
    assert cfg.stt == HOSTED_STT
    assert cfg.decider == "local"


def test_a_cloned_repo_config_cannot_name_a_hosted_job(env, tmp_path, capsys):
    # ./freefall.toml may not pick the decider or stt (CWD_CONFIG_UNTRUSTED),
    # so it does not count as the user naming them either.
    (tmp_path / "freefall.toml").write_text(f'decider = "{HOSTED_DECIDER}"\nstt = "{HOSTED_STT}"\n')
    env.setattr(config_mod, "CONFIG_PATHS", [tmp_path / "none.toml", config_mod.CWD_CONFIG])
    cfg = load_config(overrides={"provider": "ollama:m"})
    assert (cfg.decider, cfg.stt) == ("local", "off")
    assert "ignoring decider, stt" in capsys.readouterr().err


def test_named_and_kept_local_cannot_be_set_from_outside(env, tmp_path):
    user = tmp_path / "user.toml"
    user.write_text('named = ["decider", "stt"]\nkept_local = ["x"]\n')
    env.setattr(config_mod, "CONFIG_PATHS", [user])
    env.setenv("FREEFALL_NAMED", "decider,stt")
    env.setenv("FREEFALL_KEPT_LOCAL", "x")
    cfg = load_config(overrides={"provider": "ollama:m"})
    assert "decider" not in cfg.named and "stt" not in cfg.named
    assert (cfg.decider, cfg.stt) == ("local", "off")
    assert "x" not in cfg.kept_local


@pytest.mark.parametrize("stt", ["parakeet:v3", "whisper-local:base", "fake:hello", "off"])
def test_speech_on_this_computer_is_kept(env, stt):
    cfg = load_config(overrides={"provider": "ollama:m"})
    cfg.stt, cfg.named = stt, frozenset()
    assert egress.keep_local(cfg) == []
    assert cfg.stt == stt


def test_a_local_decider_is_kept_even_unnamed(env):
    cfg = load_config(overrides={"provider": "ollama:m"})
    cfg.decider, cfg.named = "structured:ollama:m", frozenset()
    notes = egress.keep_local(cfg)
    assert cfg.decider == "structured:ollama:m"
    assert not any("safety check" in n for n in notes)


def test_off_speech_refuses_before_sending():
    stt = make_stt("off", Config())
    assert isinstance(stt, OffSTT)
    with pytest.raises(SpeechOff):
        asyncio.run(stt.transcribe(b"\x00\x10" * 100, 24000))


def test_push_to_talk_with_voice_off_says_where_to_pick_a_model(monkeypatch):
    cfg = Config(provider="ollama:m", stt="off", decider="local")
    err, detail = _listen(cfg, monkeypatch)
    assert err["code"] == "audio"
    assert len(err["message"]) <= OVERLAY_CHARS
    assert "Settings > Voice" in err["message"]
    assert "Nothing was sent" in detail


def test_the_logged_config_is_json(env):
    import json

    cfg = load_config(overrides={"provider": "ollama:m"})
    logged = json.loads(json.dumps(cfg.public_dict()))
    assert logged["named"] == ["provider"]
    assert logged["kept_local"] == cfg.kept_local


def test_the_brain_start_notes_say_what_was_kept_local(env):
    from freefall.cli import serve_notes

    cfg = load_config(overrides={"provider": "ollama:m"})
    notes = serve_notes(cfg)
    assert notes[:2] == cfg.kept_local
    assert not any("safety checker" in n and "has no key" in n for n in notes)
