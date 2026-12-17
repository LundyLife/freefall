"""A TOML value must match the field it sets.

tomllib keeps strings, numbers and booleans apart, so without a check a
quoted number is stored as a str and only crashes where it is used, far from
the config file that caused it.
"""

from codecs import BOM_UTF8

import pytest

from freefall.config import ConfigError, load_config


def write(tmp_path, text: str):
    path = tmp_path / "freefall.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_utf8_config_from_windows_powershell(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEFALL_PROVIDER", raising=False)
    path = tmp_path / "freefall.toml"
    path.write_bytes(BOM_UTF8 + b'provider = "fake:demo"\r\n')
    assert load_config(path).provider == "fake:demo"


@pytest.mark.parametrize("body", [b"max_turns = [", b"# invalid UTF-8: \xff"])
def test_invalid_config_after_utf8_bom_is_rejected(tmp_path, body):
    path = tmp_path / "freefall.toml"
    path.write_bytes(BOM_UTF8 + body)
    with pytest.raises(ConfigError, match="freefall.toml"):
        load_config(path)


def test_quoted_number_is_rejected_at_load_time(tmp_path):
    # Before: cfg.max_turns == "6" and the brain dies in range(max_turns + 1)
    # with 'can only concatenate str (not "int") to str'.
    with pytest.raises(ValueError, match="max_turns"):
        load_config(write(tmp_path, 'max_turns = "6"\n'))


def test_string_for_a_list_field_is_rejected(tmp_path):
    # Before: the string is iterated character by character as bundle ids.
    with pytest.raises(ValueError, match="exclude_bundle_ids"):
        load_config(write(tmp_path, 'exclude_bundle_ids = "com.apple.Safari"\n'))


def test_string_for_a_boolean_field_is_rejected(tmp_path):
    # Before: "false" is a truthy string, so the setting silently did nothing.
    with pytest.raises(ValueError, match="dry_run"):
        load_config(write(tmp_path, 'dry_run = "false"\n'))


def test_boolean_for_an_integer_field_is_rejected(tmp_path):
    # bool is an int subclass, but max_turns = true is a mistake, not 1.
    with pytest.raises(ValueError, match="max_turns"):
        load_config(write(tmp_path, "max_turns = true\n"))


def test_integer_is_accepted_for_a_float_field(tmp_path):
    # TOML users write fps = 4, not 4.0; keep that working, as a float.
    cfg = load_config(write(tmp_path, "fps = 4\n"))
    assert cfg.fps == 4.0 and isinstance(cfg.fps, float)


def test_partial_transcript_interval_must_be_positive_and_finite(tmp_path):
    for value in ("0", "-0.1", "inf"):
        with pytest.raises(ConfigError, match="partial_every_s"):
            load_config(write(tmp_path, f"partial_every_s = {value}\n"))
    assert load_config(write(tmp_path, "partial_every_s = 0.35\n")).partial_every_s == 0.35


def test_env_list_ignores_spaces_around_commas(tmp_path, monkeypatch):
    """A space after a comma is how people write lists. The second id was
    stored as " com.two", which never matches the real bundle id, so that
    app stayed in the screenshot."""
    monkeypatch.setenv("FREEFALL_EXCLUDE_BUNDLE_IDS", "com.one, com.two, , com.three")
    monkeypatch.setenv("FREEFALL_ALLOWED_PROVIDERS", "openai, anthropic")
    cfg = load_config(write(tmp_path, ""))
    assert cfg.exclude_bundle_ids == ["com.one", "com.two", "com.three"]
    assert cfg.allowed_providers == ["openai", "anthropic"]


def test_valid_values_still_load(tmp_path):
    cfg = load_config(
        write(
            tmp_path,
            'provider = "fake:demo"\nmax_turns = 3\nfps = 2.5\ndry_run = false\n'
            'exclude_bundle_ids = ["com.apple.Safari"]\n',
        )
    )
    assert (cfg.provider, cfg.max_turns, cfg.fps, cfg.dry_run, cfg.exclude_bundle_ids) == (
        "fake:demo",
        3,
        2.5,
        False,
        ["com.apple.Safari"],
    )
